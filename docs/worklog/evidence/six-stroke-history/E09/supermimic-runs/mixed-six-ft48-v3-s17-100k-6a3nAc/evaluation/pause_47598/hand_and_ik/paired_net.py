"""Compare the six stroke commands on matched fixed FT48 balls and recoverable standing states."""
import argparse,csv,sys
from pathlib import Path
import numpy as np
import torch
a=argparse.ArgumentParser()
for arg in ('pkg','checkpoint','evaluation','output'):a.add_argument(arg,type=Path)
args=a.parse_args();out=args.output
sys.path[:0]=[str(args.pkg),str(args.pkg/'tools/supergate')]
import train
from evaluate import from_dict
from supermimic_hope.core import mixed_six
from supermimic_hope.core.nets import Actor
from supermimic_hope.core.task import STRIKE_FRAME
from supermimic_hope.core.trainer import TrainCfg,FourStrokeTask,WarpSim
from net_score import measured_score
def read(path):
    with path.open() as f:return list(csv.DictReader(f))
def write(path,rs):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,list(rs[0]),lineterminator='\n');w.writeheader();w.writerows(rs)
@torch.inference_mode()
def main():
    with np.load(mixed_six.FT48) as bank:
        orig=bank['family'];pos=bank['target_position_offset'];goal=bank['target_velocity']
    events=read(args.evaluation/'ft48_balls.csv')
    band=sorted({int(r['row']) for r in events if r['hand']=='forehand' and orig[int(r['row'])]%2})
    video=[int(r['row']) for r in read(args.evaluation/'video_examples.csv') if r['source']=='ft48']
    named=list(dict.fromkeys(video+[159470,223363,192614]))
    ids_unique=np.array(sorted(set(band+video))); assert len(band)==108 and len(ids_unique)==111
    repeats=16;rid=np.tile(ids_unique,repeats);rep=np.repeat(np.arange(repeats),len(ids_unique))
    selected=np.flatnonzero(np.isin(rid,named)|(rep==0))
    payload=torch.load(args.checkpoint,map_location='cpu',weights_only=False,mmap=True)
    cfg=from_dict(TrainCfg,payload['config']);cfg.task.stand_probability=1.
    seed=47811;torch.manual_seed(seed);n=len(rid)
    sim=WarpSim(n,cfg.device,cfg.sim,seed=seed)
    task=FourStrokeTask(sim,cfg.task,seed=seed);task.set_training_iteration(payload['iteration'])
    act=Actor(cfg.frames,cfg.actor_hidden,task.active,architecture=cfg.actor_architecture,amp=cfg.amp).to(cfg.device)
    act.load_state_dict(payload['actor']);act.eval();del payload
    ids=torch.arange(n,device=cfg.device);ix=np.searchsorted(task.raw_bank_rows,rid)
    np.testing.assert_array_equal(task.raw_bank_rows[ix],rid);ix=torch.as_tensor(ix,device=cfg.device)
    task.reset(ids);task.row[:]=ix;task.family[:]=task.q_family[ix]
    orig_stroke=task.family.cpu().numpy().copy();assert not np.any(orig_stroke%2)
    task.jit_pos.zero_();task.jit_vel.zero_();task.causal_active.zero_();task.causal_pose.fill_(-1)
    task.entry.fill_(-1);task.k.zero_();task.hold.fill_(1);task.since_stand.fill_(1000);task._tape=None
    def step(s,prev,hist,cmd_prev,code=None):
        tape=task.tape()
        if code is not None:
            tape={**tape,'hand_locked':torch.where(tape['hand_locked']>0,code+1,tape['hand_locked'])}
        obs=task.frame(s,prev,tape,noise=False)
        hist=obs[:,None].repeat(1,cfg.frames,1) if hist is None else torch.cat((hist[:,1:],obs[:,None]),1)
        u=act(hist);cmd=task.qdes(u);sim.step(torch.where(task.delay[:,None],cmd_prev,cmd))
        return u,hist,cmd
    prev=torch.zeros_like(task.q0);cmd=task.q0.clone();hist=None
    for _ in range(48):prev,hist,cmd=step(sim.state(),prev,hist,cmd)
    start=sim.state().clone();p0,h0,c0=prev.clone(),hist.clone(),cmd.clone()
    lead=torch.round(task.q_lead[ix]/task.dt).long();task.notice[:]=lead*task.dt
    rec=[];summary=[];meta=[]
    for row in ids_unique:
        j=np.flatnonzero(rid==row)[0];s=int(orig_stroke[j])
        meta.append(dict(row=int(row),in_disputed_band=int(row in band),orig_stroke=int(orig[row]),current_stroke=s,has_certified_teacher=int(task.has_teacher[ix[j]].item()),x=pos[row,0],y=pos[row,1],z=pos[row,2]))
    write(out/'tested_rows.csv',meta)
    modes=[('assigned',None)]+[(s,i) for i,s in enumerate(mixed_six.NAMES)]+[('repeat_assigned',None)]
    sample=torch.as_tensor(selected,device=cfg.device)
    for name,f in modes:
        sim.set_state(ids,start);torch.testing.assert_close(sim.state(),start,rtol=0,atol=0)
        prev,hist,cmd=p0.clone(),h0.clone(),c0.clone();states=[];film=[]
        code=torch.full_like(task.family,f) if f is not None else None
        for tick in range(STRIKE_FRAME+27):
            task.k.fill_(tick);task.hold[:]=((STRIKE_FRAME-tick)>lead).long();task._tape=None
            s=sim.state()
            if STRIKE_FRAME-5<=tick<=STRIKE_FRAME+5:states.append(s.cpu().numpy().copy())
            if tick>=STRIKE_FRAME-27:
                subset=s[sample];film.append(torch.cat((subset[:,:7],subset[:,13:44]),1).cpu().numpy().copy())
            if tick<STRIKE_FRAME+26:prev,hist,cmd=step(s,prev,hist,cmd,code)
        m=dict(touch=np.zeros((n,1),bool),touch_time=np.full((n,1),np.nan))
        aux=measured_score(np.arange(-5,6)*task.dt,np.stack(states,axis=1),orig_stroke,task.q_pos[ix].cpu().numpy(),task.q_vin[ix].cpu().numpy(),task.q_spin[ix].cpu().numpy(),np.zeros(1),1.95,mesh_result=m,table_y=-.34)
        hits=m['touch'][:,0];legal=m['legal'][:,0];passed=aux['height']>0;between=passed&(np.abs(aux['net_y']+.34)<.7625)
        assert np.all(~legal|passed) and np.all(~passed|hits)
        face_dot=np.einsum('ij,ij->i',aux['normal'],goal[rid]/np.linalg.norm(goal[rid],axis=1,keepdims=True))
        for i,row in enumerate(rid):
            rec.append(dict(row=int(row),replicate=int(rep[i]),command=name,actual_command=int(orig_stroke[i] if f is None else f),contact=int(hits[i]),net_clear=int(passed[i]),net_between_sidelines=int(between[i]),legal=int(legal[i]),
                            net_vertical_margin_m=aux['height'][i],net_y_m=aux['net_y'][i],landing_x_m=aux['xy'][i,0],landing_y_m=aux['xy'][i,1],physical_face_dot_command=face_dot[i]))
        for row in ids_unique:
            msk=rid==row
            summary.append(dict(row=row,command=name,n=int(msk.sum()),contacts=int(hits[msk].sum()),net_clear=int(passed[msk].sum()),net_between_sidelines=int(between[msk].sum()),legal=int(legal[msk].sum())))
        if name!='repeat_assigned':
            np.savez_compressed(out/('motion_'+name+'.npz'),row=rid[selected],rep=rep[selected],pos=np.stack(film,axis=1),t_pose=np.arange(-27,27)*task.dt,
                hit=hits[selected],t_hit=m['touch_time'][selected,0],net_clear=passed[selected],legal=legal[selected],target=pos[rid[selected]],vin=task.q_vin[ix[sample]].cpu().numpy(),spin=task.q_spin[ix[sample]].cpu().numpy(),
                point=aux['point'][selected],vout=aux['vout'][selected],wout=aux['wout'][selected],notice=task.notice[sample].cpu().numpy())
        bmask=np.isin(rid,band)
        print(name,'band totals',int(bmask.sum()),int(hits[bmask].sum()),int(passed[bmask].sum()),int(between[bmask].sum()),int(legal[bmask].sum()),flush=True)
    write(out/'paired_net_trials.csv',rec);write(out/'paired_net_summary.csv',summary)
main()
