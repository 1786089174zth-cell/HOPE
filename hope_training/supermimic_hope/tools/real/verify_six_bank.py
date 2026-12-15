"""Offline six-stroke IK, verified against both training contact and the MuJoCo blade.

The input is the same fixed/stream split and the 50 Hz reference clock as training.
The output keeps the split, question ID, stroke, adapted reference and result of each test.
Run this beside the checkpoint without starting the training policy.
"""
import argparse
import csv
import gzip
import hashlib
import importlib
import json
import os
import subprocess
import sys
import sysconfig
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

PKG = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PKG), str(PKG / "tools/supergate")]
import train  # resolve the same runtime dependencies as the training program
import mujoco
from scipy.interpolate import CubicHermiteSpline, CubicSpline
from scipy.spatial import ConvexHull, cKDTree
from check_window_landing import fly, score
from evaluate import from_dict
from supermimic_hope import a3
from supermimic_hope.core import mixed_six as six
from supermimic_hope.core.task import FourStrokeTask, RIGHT_ARM, STRIKE_FRAME, _envelope, contacted_return, paddle_contact
from supermimic_hope.core.trainer import TrainCfg, WarpSim

ADAPTED = np.array([2, 5, 8, *RIGHT_ARM])
CAP = np.array([.32, .26, .30, *([1.20] * 7)])
STAGES = ["unattempted", "no_pose", "velocity_limit", "clip_joint_limit",
          "swept_no_contact", "swept_no_legal_return", "mesh_no_contact",
          "wrong_blade_face", "blade_rim", "arm_or_handle_contact", "mesh_no_legal_return",
          "clearance_below_1cm", "verified"]
PASS = len(STAGES) - 1
NAMES_ZH = ["原地正手", "原地反手", "视频正手", "跨步反手", "右移重心正手（平滑版）", "左移重心反手"]
STAMPS = np.arange(-5, 6)
DIAGNOSTIC_ROWS = [132640, 159470, 223363, 192614, 246773, 138684, 236772]

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def atomic_npz(path, **arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(tmp, path)

def features(pos, vel):
    speed = np.linalg.norm(vel, axis=1, keepdims=True)
    return np.column_stack((pos / [.10, .08, .09], vel / np.maximum(speed, 1e-8) / .3, speed / 1.5))

def load_questions():
    batches = []
    seeds = []
    seen_static = set()
    with np.load(six.FT48) as data:
        original = data["family"]
    for split_id, name in enumerate(("train", "heldout")):
        bank, adapter, rows, taught, n_static, offset = six.load_bank(name, revised=True, early_prepare=True)
        is_stream = np.arange(len(rows)) >= n_static
        residual = np.zeros(len(rows))
        for archive in (["train", "train_boundary"] if name == "train" else ["heldout"]):
            with six.flight_archive(archive) as flights:
                picked = flights["match"]
                ix = np.searchsorted(rows, offset + flights["rows"][picked])
                assert np.array_equal(rows[ix], offset + flights["rows"][picked])
                t = flights["truth"][picked, 0]
                residual[ix] = t - np.rint(t / a3.CONTROL_DT) * a3.CONTROL_DT
        static_ids = set(rows[:n_static].tolist())
        assert static_ids.isdisjoint(seen_static)
        seen_static.update(static_ids)
        src_family = np.full(len(rows), -1, np.int8)
        src_family[:n_static] = original[rows[:n_static]]
        batches.append(dict(row=rows, stream=is_stream, split=np.full(len(rows), split_id, np.int8),
            family=adapter["family"], source_family=src_family, notice=bank["time_to_strike"],
            question=np.column_stack((bank["target_position_offset"], bank["incoming_velocity"],
                bank["incoming_spin"], residual)), cmd=bank["target_velocity"]))
        if not split_id:
            seeds.append((rows[taught], adapter["family"][taught],
                np.column_stack((adapter["waist"][taught], adapter["delta_q"][taught], adapter["delta_dq"][taught]))))
    data = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
    assert np.isfinite(data["question"]).all() and np.isfinite(data["cmd"]).all()
    assert np.all(np.linalg.norm(data["cmd"],axis=1)>.01)
    return data, seeds

def blade_outline(model):
    site = model.site(a3.RACKET_SITE).id
    geom = model.geom("right_racket_collision").id
    mesh = model.geom_dataid[geom]
    start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    verts = model.mesh_vert[start:start+count] @ d.geom_xmat[geom].reshape(3,3).T + d.geom_xpos[geom]
    local = (verts-d.site_xpos[site]) @ d.site_xmat[site].reshape(3,3)
    lo, hi = local[:,1].min(), local[:,1].max()
    rim = np.unique(np.round(local[np.abs(local[:,1]-hi)<1e-5][:,[0,2]],6), axis=0)
    hull = ConvexHull(rim)
    # Qhull returns outward normals n and b with n*x+b <= 0 for interior points.
    return np.column_stack((-hull.equations[:,:2], hull.equations[:,2])), (lo+hi)/2

def compile_native(path):
    src = Path(__file__).with_name("six_ik_native.cpp")
    lib = Path(mujoco.__file__).resolve().parent
    engine = sorted(lib.glob("libmujoco.so.*"))[0]
    shared = path / "six_ik_native.so"
    stamp = path / "source.sha256"
    key = digest(src) + ":" + mujoco.__version__ + ":" + sysconfig.get_config_var("SOABI")
    if not (shared.exists() and stamp.exists() and stamp.read_text() == key):
        tmp = shared.with_suffix(".tmp.so")
        subprocess.run(["g++", "-std=c++17", "-fPIC", "-shared", "-O3", "-march=native", "-fopenmp",
            "-DEIGEN_DONT_PARALLELIZE", "-I/usr/include/eigen3", "-I"+sysconfig.get_path("include"),
            "-I"+str(lib/"include"), str(src), "-o", str(tmp), "-L"+str(lib),
            "-Wl,-rpath,"+str(lib), "-l:"+engine.name], check=True)
        os.replace(tmp, shared); stamp.write_text(key)
    sys.path.insert(0, str(path))
    return importlib.import_module("six_ik_native")

class Clocks:
    def __init__(self, config, native, threads, *, cpu=False, original_path=False, base_ik=False):
        cfg = from_dict(TrainCfg, json.loads(config.read_text()))
        if not (cfg.task.mixed_six_revised and cfg.task.mixed_six_early_prepare and cfg.task.retime_probability==0):
            raise ValueError("The verifier needs the six-stroke v3 reference clock")
        if base_ik:
            cfg.task.shared_ik_sha256 = ""
        if cpu:
            from entry_replica import CpuSim
            cfg.device = "cpu"
            # Refit from original full motions, independent of a previous supplement.
            if not cfg.task.smooth_forehands:
                cfg.task.adaptive_teacher_sha256 = ""
            cfg.task.compact_notice_s = 0.
            cfg.task.fixed_notice_weights = ()
            sim = CpuSim(6, "cpu", contact="training", handoff=0.)
            sim.cfg = cfg.sim
        else:
            sim = WarpSim(6, cfg.device, cfg.sim, seed=17)
        task = FourStrokeTask(sim, cfg.task, seed=17)
        ids = torch.arange(6, device=cfg.device)
        task.reset(ids)
        task.family[:] = ids
        if cfg.task.smooth_forehands:
            task.notice.fill_(.90 if original_path else (.38 if cfg.task.shared_forehands else .50))
        task.row[:] = ids
        task.has_teacher[ids] = False
        if task.selector is not None:
            # Build unadapted reference grids; the solver applies each correction exactly once.
            saved_pairs = task.teacher_pairs[ids].clone()
            task.teacher_pairs[ids] = 0
        task.q_dq[ids] = 0.; task.q_ddq[ids] = 0.; task.waist_adapter[ids] = 0.
        task.hold.zero_(); task.causal_active.zero_(); task.direct.zero_(); task.free.zero_()
        task.entry.fill_(-1); task.jit_pos.zero_(); task.jit_vel.zero_()
        states = []
        for k in range(140):
            task.k.fill_(k)
            states.append(task._reference()[0].clone())
        if task.selector is not None:
            task.teacher_pairs[ids] = saved_pairs
        self.state = torch.stack(states,1)
        self.base = self.state.cpu().numpy().astype(float)
        self.task, self.device, self.dt = task, cfg.device, task.dt
        self.adapt_t = torch.as_tensor(ADAPTED,device=cfg.device)
        model = mujoco.MjModel.from_xml_path(str(a3.GATE3_XML))
        polygon, mid = blade_outline(model)
        self.native = native.Batch(str(a3.GATE3_XML), list(a3.JOINTS), list(ADAPTED), polygon, mid, threads)
        self.weights, self.mesh_grids, self.whole_grids = [], [], []
        self.gate_pos, self.gate_vel = [], []
        ticks = np.arange(140); seconds = (ticks-STRIKE_FRAME)*task.dt
        for f in range(6):
            t = (torch.arange(140, device=cfg.device)-STRIKE_FRAME).float()*task.dt
            weights = torch.stack(_envelope(t,.60 if f==1 else .50),-1)
            if cfg.task.professor_timing and f in (2, 4):
                weights = task.forehand_weights.clone()
            weights[-1] = 0.  # training returns to its idle reference at LAST_FRAME
            self.weights.append(weights)
            w = weights.cpu().numpy()
            base = self.base[f]
            pose = np.column_stack((base[:,:7],base[:,13:44],w[:,:2]))
            for i in range(1,len(pose)):
                if pose[i,:][3:7] @ pose[i-1,3:7] < 0: pose[i,3:7]*=-1
            marks=STRIKE_FRAME+STAMPS
            grid=CubicSpline(seconds[marks],pose[marks],axis=0)(np.arange(-75,76)*.001)
            grid[:,3:7]/=np.linalg.norm(grid[:,3:7],axis=1,keepdims=True)
            self.mesh_grids.append(np.ascontiguousarray(grid))
            # Frame 139 resets to the idle reference. The simulator does not command
            # a half-tick Hermite jump between the end of the clip and that reset.
            half=np.arange(277)*(.5*task.dt)+seconds[0]
            whole=CubicSpline(seconds[:-1],pose[:-1],axis=0)(half)
            whole[:,3:7]/=np.linalg.norm(whole[:,3:7],axis=1,keepdims=True)
            # The source clips specify joint velocity as well as pose. Use a Hermite
            # curve for their full-motion joint limits and sampled clearance.
            joint_curve=CubicHermiteSpline(seconds[:-1],pose[:-1,7:],
                np.column_stack((base[:-1,44:],w[:-1,2:])),axis=0)
            whole[:,7:]=joint_curve(half)
            self.whole_grids.append(np.ascontiguousarray(whole))
            self.gate_pos.append(torch.tensor(whole[:,np.r_[7+ADAPTED,38,39]],dtype=torch.float32,device=self.device))
            self.gate_vel.append(torch.tensor(joint_curve(half,1)[:,np.r_[ADAPTED,31,32]],dtype=torch.float32,device=self.device))
        self.lo=self.tensor(a3.QDES_LO[ADAPTED])
        self.hi=self.tensor(a3.QDES_HI[ADAPTED])

    def tensor(self, a):
        return torch.as_tensor(a,device=self.device,dtype=torch.float32)

    def adapted(self, f, params, marks):
        prm=self.tensor(params)
        states=self.state[f,marks][None].expand(len(prm),-1,-1).clone()
        w=self.weights[f][marks]
        for dest,k in ((13,0),(44,2)):
            states[:,:,dest+self.adapt_t] += w[:,k,None]*prm[:,None,:10]
            states[:,:,dest+self.adapt_t[3:]] += w[:,k+1,None]*prm[:,None,10:]
        return states

    def check_limits(self, f, params):
        p=self.tensor(params)
        speed=torch.nn.functional.pad(p[:,10:],(3,0))
        def corrected(base):
            return base[:,:10]+base[:,10,None]*p[:,None,:10]+base[:,11,None]*speed[:,None,:]
        q=corrected(self.gate_pos[f]); v=corrected(self.gate_vel[f])
        return ((q >= self.lo-1e-5)&(q<=self.hi+1e-5)&(v.abs()<=16.00001)).all(dim=(1,2)).cpu().numpy()

    def swept(self,f,params,questions,notice):
        t=self.dt
        states=self.adapted(f,params,STRIKE_FRAME+STAMPS)
        flat=states.reshape(-1,75)
        sign=self.tensor(np.full(len(flat),1. if f%2==0 else -1.))
        racket=tuple(v.reshape(len(states),11,3) for v in self.task.racket(self.task.kin(flat),sign))
        prev=tuple(v[:,:-1].reshape(-1,3) for v in racket)
        cur=tuple(v[:,1:].reshape(-1,3) for v in racket)
        q=self.tensor(questions)
        ball,vin,spin=(q[:,None,k:k+3].expand(-1,10,-1).reshape(-1,3) for k in (0,3,6))
        countdown=(q[:,9,None]-self.tensor(STAMPS[1:]*t)).reshape(-1)
        hit,legal,_=contacted_return(ball,vin,spin,countdown,prev,cur,t,table_y=getattr(self,"table_y",-.34))
        hit,legal=hit.reshape(-1,10),legal.reshape(-1,10)
        earliest=hit.to(torch.int32).argmax(dim=1)
        first=legal[torch.arange(len(states),device=self.device),earliest]
        return hit.any(dim=1).cpu().numpy(),(first&hit.any(dim=1)).cpu().numpy()

    def exact_pose(self,f,params,q,cmd):
        states=self.adapted(f,params,[STRIKE_FRAME])[:,0]
        sgn=self.tensor(np.full(len(states),1. if f%2==0 else -1.))
        pos,vel,norm=self.task.racket(self.task.kin(states),sgn)
        goal=self.tensor(cmd);unit=torch.nn.functional.normalize(goal,dim=1)
        dp=self.tensor(q[:,:3])-pos
        axial=(dp*norm).sum(1,keepdim=True)
        # Permit the documented off-centre contact patches of already fitted teachers.
        correct=(axial[:,0]-(.0204 if f%2==0 else .0336)).abs()<=.048
        correct&=(dp-axial*norm).norm(dim=1)<=.085
        correct&=(unit*norm).sum(dim=1)>=.98
        velok=(goal-vel).norm(dim=1)<=.32
        return correct.cpu().numpy(),velok.cpu().numpy()

    def grade(self,f,params,questions,cmd,notice,pose_ok,vel_ok):
        stage=np.ones(len(params),np.int8); land=np.full((len(params),2),np.nan,np.float32)
        stage[pose_ok]=2
        rates_ok=(np.max(abs(params[:,10:]),axis=1)<=10.00001)
        ix=np.flatnonzero(pose_ok & vel_ok & rates_ok & np.isfinite(params).all(axis=1))
        if not len(ix):return stage,land
        stage[ix]=3
        ix=ix[self.check_limits(f,params[ix])]
        if not len(ix):return stage,land
        stage[ix]=4
        touched,returned=self.swept(f,params[ix],questions[ix],notice[ix])
        stage[ix[touched]]=5
        ix=ix[returned]
        if not len(ix):return stage,land
        impact=self.native.mesh(self.mesh_grids[f],np.ascontiguousarray(params[ix]),questions[ix],1 if f%2==0 else -1)
        code=impact[:,0].astype(int)
        stage[ix]=np.take([6,10,7,8,9],code)
        good=(code==1)&(impact[:,13]>=-notice[ix]-1e-7)
        ix,impact=ix[good],impact[good]
        if not len(ix):return stage,land
        tt=lambda x: torch.as_tensor(np.ascontiguousarray(x),dtype=torch.double)
        vo,wo=paddle_contact(tt(impact[:,4:7]),tt(impact[:,7:10]),tt(impact[:,10:13]),tt(questions[ix,6:9]),with_spin=True)
        xy,legal=fly(impact[:,1:4],vo.numpy(),wo.numpy(),1.95,getattr(self,"table_y",-.34))
        ix=ix[legal]
        if not len(ix):return stage,land
        stage[ix]=11
        safe=self.native.clear(self.whole_grids[f],params[ix]).astype(bool)
        stage[ix[safe]]=PASS;land[ix[safe]]=xy[legal][safe]
        return stage,land

class Audit:
    def __init__(self, args):
        self.args=args
        self.data, seeds=load_questions()
        d=self.data
        train_rows=d['row'][d['split']==0]
        if args.additional_seeds:
            with np.load(args.additional_seeds) as z:
                raw=z['raw']
                if not np.isin(raw,train_rows).all():
                    raise ValueError('Additional seeds must come from the training split')
                seeds.append((raw,z['family'],np.column_stack((z['waist'],z['delta_q'],z['delta_dq']))))
        sr,sf,sp=(np.concatenate(vals) for vals in zip(*seeds))
        # np.searchsorted on the train partition preserves raw row identity.
        si=np.searchsorted(train_rows,sr)
        np.testing.assert_array_equal(train_rows[si],sr)
        self.pos=d['question'][:,:3]
        self.features=features(self.pos,d['cmd'])
        self.pools=[];self.exact=[]
        for f in range(6):
            mask=sf==f;pool=sp[mask];indices=si[mask]
            tree=cKDTree(self.features[indices])
            _,nearest=tree.query(self.features,k=2,workers=args.threads)
            self.pools.append((pool.astype('f4'),nearest))
            known={}
            for i,j in enumerate(indices):
                known.setdefault(int(j),[]).append(i)
            self.exact.append(known)
        native=compile_native(args.output/'build')
        self.clock=Clocks(args.config,native,args.threads)
        self.boundary=json.loads((six.ASSETS/'contract_v2.json').read_text())['boundary_width_m']
        self.context=self.make_context()

    def make_context(self):
        d=self.data
        return dict(version=1,source_ft48_sha256=six.sha(six.FT48),config_sha256=digest(self.args.config),
            solver_sha256=digest(__file__),native_sha256=digest(Path(__file__).with_name('six_ik_native.cpp')),
            training_task_sha256=digest(PKG/'supermimic_hope/core/task.py'),
            mesh_scorer_sha256=digest(PKG/'tools/supergate/check_window_landing.py'),
            six_manifest_sha256=digest(six.ASSETS/'manifest.json'),asset_contract_sha256=digest(six.ASSETS/'contract_v3.json'),
            robot_xml_sha256=digest(a3.GATE3_XML),mujoco=mujoco.__version__,
            seed_sha256=digest(self.args.additional_seeds) if self.args.additional_seeds else None,
            table={'net_x_m':1.95,'table_centre_y_m':-.34,'net_top_m':.9125,'ball_radius_m':.02},
            signs=['positive face: forehand','negative face: backhand'],stroke_order=list(six.NAMES),
            stage_names=STAGES,scope='all six strokes for each eligible fixed or matched stream question',
            reference='50 Hz training reference, fixed HOME; known stroke at impact; no actor or PD rollout',
            acceptance='bounded pose and velocity, full reference joint limits, first legal swept return, first legal correct-face mesh return, at least 1 cm sampled body/table clearance',
            search='bounded damped least squares from training-only nearest verified poses; two initial patches for each pair, two more for assigned or boundary failures',
            rows_by_split=[[int(np.sum((d['split']==s)&(d['stream']==b))) for b in (0,1)] for s in (0,1)],
            chunk=self.args.chunk,boundary_width_m=self.boundary)
        
    @torch.inference_mode()
    def shard(self,ids):
        d=self.data;c=self.clock;n=len(ids)
        stage=np.zeros((n,6),np.int8);tries=np.zeros_like(stage)
        params=np.full((n,6,17),np.nan,'f4');land=np.full((n,6,2),np.nan,'f4')
        prior=np.zeros((n,6),bool)
        assigned=d['family'][ids]
        overlap=np.abs(self.pos[ids,1]+.275)<=self.boundary+1e-7
        # Also include the entire disagreement with the professor's original fore/backhand.
        orig=d['source_family'][ids]
        overlap|=(orig>=0)&(orig%2!=assigned%2)
        for f in range(6):
            sgn=1 if f%2==0 else -1
            pool,near=self.pools[f]
            base=c.base[f,STRIKE_FRAME]
            lo=np.maximum(-CAP,np.asarray(a3.QDES_LO)[ADAPTED]-base[13+ADAPTED])
            hi=np.minimum(CAP,np.asarray(a3.QDES_HI)[ADAPTED]-base[13+ADAPTED])
            bounds=np.ascontiguousarray(np.stack((lo,hi)))
            def grade(loc,prm,pose,vel,known=False):
                if not len(loc):return
                for start in range(0,len(loc),self.args.grade_batch):
                    sub=slice(start,start+self.args.grade_batch);local=loc[sub];j=ids[local]
                    values=prm[sub].astype('f4')
                    st,xy=c.grade(f,values,d['question'][j],d['cmd'][j],d['notice'][j],pose[sub],vel[sub])
                    tries[local,f]+=1
                    stage[local,f]=np.maximum(stage[local,f],st)
                    good=local[st==PASS];params[good,f]=values[st==PASS]
                    land[good,f]=xy[st==PASS]
                    if known:prior[good,f]=True
            known=self.exact[f]
            exact=np.array([k for k,i in enumerate(ids) if int(i) in known],dtype=int)
            if len(exact):
                for k in range(max(len(known[int(ids[j])]) for j in exact)):
                    local=np.array([j for j in exact if stage[j,f]!=PASS and len(known[int(ids[j])])>k],int)
                    if not len(local):continue
                    j=ids[local];p=pool[[known[int(i)][k] for i in j]]
                    a,b=c.exact_pose(f,p,d['question'][j],d['cmd'][j])
                    grade(local,p,a,b,True)
            recipes=[(0.,0.,0),(-.045 if sgn==1 else .04,.06,0),(.05 if sgn==1 else -.045,.035,1),(-.055,.105,1)]
            for idx,(patch,lift,nearest) in enumerate(recipes):
                test=stage[:,f]!=PASS
                if idx>=2:test&=(assigned==f)|overlap
                local=np.flatnonzero(test)
                if not len(local):continue
                j=ids[local]; guess=pool[near[j,nearest],:10]
                result=c.native.fit(base,d['question'][j,:3],d['cmd'][j],guess,bounds,sgn,patch,lift)
                pose=(result[:,17]<=.048)&(result[:,18]>=.98)
                grade(local,result[:,:17],pose,result[:,19]<=.32)
        assert (stage>0).all() and np.array_equal(np.isfinite(params).all(axis=2),stage==PASS)
        return dict(index=ids,row=d['row'][ids],split=d['split'][ids],stream=d['stream'][ids],
            family=assigned,source_family=orig,boundary=overlap,stage=stage,tries=tries,
            previous_reference=prior,parameters=params,mesh_landing=land)

    def compare_to_project(self,group):
        """Rescore representative accepted examples with the unmodified Python mesh implementation."""
        d=self.data; results=[]
        for f in range(6):
            ok=np.flatnonzero(group['stage'][:,f]==PASS)
            if not len(ok):continue
            chosen=ok[np.unique(np.linspace(0,len(ok)-1,min(len(ok),12),dtype=int))]
            ids=group['index'][chosen]
            states=self.clock.adapted(f,group['parameters'][chosen,f],STRIKE_FRAME+STAMPS).cpu().numpy()
            task=self.clock.task
            for start in range(0,len(chosen),task.N):
                use=chosen[start:start+task.N]
                count=len(use)
                pp=self.clock.tensor(np.resize(group['parameters'][use,f],(task.N,17)))
                task.family.fill_(f)
                task.has_teacher[task.row]=True
                task.waist_adapter[task.row]=pp[:,:3]
                task.q_dq[task.row]=pp[:,3:10]
                task.q_ddq[task.row]=pp[:,10:]
                for k,stamp in enumerate(STAMPS):
                    task.k.fill_(STRIKE_FRAME+int(stamp))
                    np.testing.assert_allclose(task._reference()[0][:count].cpu().numpy(),
                        states[start:start+count,k],rtol=1e-5,atol=5e-6)
            q=d['question'][ids];m=dict(touch=np.zeros((len(ids),1),bool),touch_time=np.full((len(ids),1),np.nan))
            paired={}
            score(STAMPS*self.clock.dt,states,np.full(len(ids),f),q[:,:3],q[:,3:6],q[:,6:9],np.zeros(1),1.95,
                    mesh_result=m,paired=paired,arrival_offset=q[:,9],table_y=-.34)
            xy=paired["xy"]
            for k,i in enumerate(ids):
                results.append(dict(row=int(d['row'][i]),family=int(f),native_legal=True,
                    project_hit=bool(m['touch'][k,0]),project_legal=bool(m['legal'][k,0]),
                    landing_difference_m=float(np.linalg.norm(group['mesh_landing'][chosen[k],f]-xy[k,0]))))
        return results

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('config',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--additional-seeds',type=Path)
    p.add_argument('--threads',type=int,default=22)
    p.add_argument('--chunk',type=int,default=2048)
    p.add_argument('--grade-batch',type=int,default=384)
    p.add_argument('--probe',action='store_true')
    args=p.parse_args()
    for folder in (args.output/'build',args.output/'shards'):folder.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    started=time.monotonic()
    with torch.inference_mode():
        job=Audit(args)
        d=job.data
        if args.probe:
            rng=np.random.default_rng(17)
            groups=[np.flatnonzero(np.isin(d['row'],DIAGNOSTIC_ROWS))]
            groups.extend(rng.choice(np.flatnonzero((d['split']==s)&(d['stream']==stream)),48,replace=False)
                          for s in (0,1) for stream in (0,1))
            ids=np.unique(np.concatenate(groups))
            probe=job.shard(ids);atomic_npz(args.output/'probe.npz',**probe)
            checks=job.compare_to_project(probe)
            (args.output/'probe_checks.json').write_text(json.dumps(checks,indent=2))
            print('probe',len(ids),'verified',np.sum(probe['stage']==PASS,axis=0).tolist(),
                'mesh agreement',sum(x['project_legal'] for x in checks),'/',len(checks),'seconds',round(time.monotonic()-started,1),flush=True)
            for i,r in enumerate(probe['row']):
                if r in DIAGNOSTIC_ROWS:print('example',r,probe['stage'][i].tolist(),flush=True)
            if not checks or not all(x['project_legal'] for x in checks) or max(x['landing_difference_m'] for x in checks)>.025:
                raise RuntimeError('Independent first-contact mesh check failed')
            return
        path=args.output/'manifest.json'
        if path.exists() and json.loads(path.read_text())!=job.context:
            raise RuntimeError('Existing shards have a different manifest')
        if not path.exists():
            temp=path.with_suffix('.tmp');temp.write_text(json.dumps(job.context,indent=2));os.replace(temp,path)
        n=len(d['row'])
        for start in range(0,n,args.chunk):
            dest=args.output/'shards'/f'{start:07d}.npz'
            end=min(start+args.chunk,n); ids=np.arange(start,end)
            if dest.exists():
                with np.load(dest) as prior:
                    if not np.array_equal(prior['index'],ids) or not np.array_equal(prior['row'],d['row'][ids]):
                        raise RuntimeError(f'Invalid saved shard {dest}')
                continue
            group=job.shard(ids);atomic_npz(dest,**group)
            assigned=group['stage'][np.arange(len(ids)),group['family']]==PASS
            any_ok=(group['stage']==PASS).any(axis=1)
            print(f'{end}/{n} | original {sum(assigned)}/{len(ids)} | any {sum(any_ok)}/{len(ids)} | wall {time.monotonic()-started:.1f}s',flush=True)
        print('All row/stroke pairs completed.',flush=True)

if __name__=='__main__':
    main()
