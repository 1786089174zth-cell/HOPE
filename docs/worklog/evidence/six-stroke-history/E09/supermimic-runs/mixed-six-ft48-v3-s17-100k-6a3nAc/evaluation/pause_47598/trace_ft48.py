"""Trace the training collector, freezing the checkpoint's online (collection) actor."""
import argparse
import csv
import sys
from pathlib import Path
import numpy as np
import torch
ap=argparse.ArgumentParser()
ap.add_argument('package',type=Path)
ap.add_argument('checkpoint',type=Path)
ap.add_argument('out',type=Path)
ap.add_argument('--worlds',type=int,default=256)
ap.add_argument('--ticks',type=int,default=2200)
ap.add_argument('--seed',type=int,default=137)
args=ap.parse_args()
sys.path.insert(0,str(args.package))
import train
from evaluate import from_dict
from supermimic_hope.core.trainer import Trainer, TrainCfg
from supermimic_hope.core import task as core, mixed_six

payload=torch.load(args.checkpoint,map_location='cpu',mmap=True,weights_only=False)
cfg=from_dict(TrainCfg,payload['config'])
assert cfg.task.planner_replay_split=='train' and cfg.task.mixed_six_early_prepare
cfg.num_envs,cfg.buffer_steps,cfg.capture,cfg.seed=args.worlds,4,False,args.seed
runner=Trainer(cfg)
runner.actor.load_state_dict(payload['actor'])
it=payload['iteration']
del payload
task=runner.task
task.set_training_iteration(it)
runner.push_eval=True
dev=cfg.device
ids=torch.arange(cfg.num_envs,device=dev)
task.reset(ids,initial=True)
runner.a_prev.zero_();runner.a_prev2.zero_();runner.q_prev=task.q0.clone()
frame=task.frame(runner.sim.state(),runner.a_prev,task.tape(),noise=True)
runner.history=frame[:,None].repeat(1,cfg.frames,1)
raw=torch.as_tensor(task.raw_bank_rows,device=dev)
capture={}
inside=False
base_strike,base_paddle,base_flight=core.contacted_return,core.paddle_contact,core._masked_landing
def intercept_strike(ball,incoming,spin,tts,previous,current,dt,**kw):
    global inside
    inside=True
    capture.clear()
    try:
        result=base_strike(ball,incoming,spin,tts,previous,current,dt,**kw)
        capture.update(previous=previous,current=current)
        return result
    finally:inside=False

def intercept_paddle(vin,vel,face,spin,**kw):
    result=base_paddle(vin,vel,face,spin,**kw)
    if inside:
        capture.update(vin_hit=vin,surface=vel,normal=face,spin=spin,vout=result[0],wout=result[1])
    return result

def intercept_flight(point,vel,spin,active,**kw):
    result=base_flight(point,vel,spin,active,**kw)
    if inside:
        capture.update(point=point,xy=result[0],clear=result[1],landed=result[2])
    return result
core.contacted_return,core.paddle_contact,core._masked_landing=intercept_strike,intercept_paddle,intercept_flight
base_observe=task.observe
pose_history=[]
window_history=[]
seen_ticks=0
def record_trace(state,tape,info):
    global seen_ticks
    seen_ticks+=1
    if seen_ticks <= 1250:
        limit=112
        pose_history.append(stack([task.flight_serial[:limit],task.k[:limit],state[:limit,:7],state[:limit,13:44],
                                   tape['tpos'][:limit],tape['vin'][:limit],tape['spin'][:limit]]))
    r0,_,n0=capture['previous']
    r1,_,n1=capture['current']
    tm=tape['tts']
    active=(tm.abs()<=.10) & (task.hold==0) & ~task.ball_outcomes[:,2] & ~task.causal_active
    j=active.nonzero().flatten()
    if not len(j):
        return
    r0,n0,r1,n1=(x[j] for x in (r0,n0,r1,n1))
    v,w,p=(tape[k][j] for k in ('vin','spin','tpos'))
    a=-.124539156*v.norm(dim=1,keepdim=True)*v+.003992791*torch.cross(w,v,dim=1)
    a[:,2]-=9.81
    age=(-tm[j]).clamp(-.12,.12)[:,None]
    b0=p+v*(age-task.dt)+.5*a*(age-task.dt).square()
    b1=p+v*age+.5*a*age.square()
    s=torch.where(((b0-r0)*n0).sum(dim=1,keepdim=True)<0,-1.,1.)
    n0,n1=n0*s,n1*s
    d0=((b0-r0)*n0).sum(1)-.02
    d1=((b1-r1)*n1).sum(1)-.02
    crosses=(d0>=0)&(d1<0)
    alpha=(d0/(d0-d1).clamp_min(1e-6)).clamp(0,1)[:,None]
    n=torch.nn.functional.normalize(torch.lerp(n0,n1,alpha),dim=1)
    rel=torch.lerp(b0,b1,alpha)-torch.lerp(r0,r1,alpha)
    radial=(rel-(n*rel).sum(1,keepdim=True)*n).norm(dim=1)
    atdisc=crosses & (radial<=.085)
    window_history.append(stack([j,task.flight_serial[j],tm[j],crosses,radial,atdisc,info['physical_hit'][j]]))

cols_done=['env','serial','row','family','stream','teacher','lead','mesh_proxy_contact','training_legal']
done_batches=[]
hit_batches=[]
# Each value comes from the actual swept scorer or actor tape of the same tick.
xyzcols=['point','vin_hit','surface','normal','spin','vout','wout','nominal','cmd','public_cmd','nominal_vin','center_vel','signed_face','ref_pos','ref_vel','ref_face','actual_pos']
cols_hit=['env','serial','true_tts_at_tick','public_tts_at_tick','goal_visible','style','teacher_active','hand_code_sign','landing_x','landing_y','net_clearance','landed','training_legal','impact_clock_s']+[k+'_'+a for k in xyzcols for a in 'xyz']
def stack(columns):
    return torch.cat([t.float().reshape(len(t),-1) for t in columns],dim=1).detach().cpu().numpy()
def observe(s,tape,reward,info,terminated,truncated):
    record_trace(s,tape,info)
    available=~task.ball_outcomes[:,2] & (task.hold==0)
    hit=info['physical_hit'] & available
    done=available & ((task.k>=core.STRIKE_FRAME+6)|terminated|truncated)
    j=hit.nonzero().flatten()
    if len(j):
        r0,v0,n0=[a[j] for a in capture['previous']]
        r1,v1,n1=[a[j] for a in capture['current']]
        age=(-tape['tts'][j]).clamp(-.12,.12)[:,None]
        origin=tape['tpos'][j]; v=tape['vin'][j]; w=tape['spin'][j]
        acc=-.124539156*v.norm(dim=-1,keepdim=True)*v+.003992791*torch.cross(w,v,dim=-1)
        acc[:,2]-=9.81
        before=origin+v*(age-task.dt)+.5*acc*(age-task.dt).square()
        after=origin+v*age+.5*acc*age.square()
        sign=torch.where(((before-r0)*n0).sum(-1,keepdim=True)<0,-1.,1.)
        da=((before-r0)*n0*sign).sum(-1)-.02
        db=((after-r1)*n1*sign).sum(-1)-.02
        alpha=(da/(da-db).clamp_min(1e-6)).clamp(0,1)[:,None]
        assert torch.allclose(torch.lerp(before,after,alpha),capture['point'][j],atol=2e-5)
        # Retain the signed face of the policy, distinct from the two-sided collision plane.
        face_signed=torch.nn.functional.normalize(torch.lerp(n0,n1,alpha),dim=1)
        ref_pos,ref_vel,ref_face=task.racket(task.kin(tape['ref'][j]),tape['sign'][j])
        vectors={k:capture[k][j] for k in ('point','vin_hit','surface','normal','spin','vout','wout')}
        vectors.update(nominal=origin,cmd=tape['tvel'][j],public_cmd=tape['obs_tvel'][j],nominal_vin=v,
                       center_vel=torch.lerp(v0,v1,alpha),signed_face=face_signed,ref_pos=ref_pos,ref_vel=ref_vel,
                       ref_face=ref_face,actual_pos=torch.lerp(r0,r1,alpha))
        hit_batches.append(stack([j,task.flight_serial[j],tape['tts'][j],tape['obs_tts'][j],tape['goal_visible'][j],
            tape['hand_locked'][j],tape['stroke_reference'][j],tape['public_face_sign'][j],capture['xy'][j],
            capture['clear'][j],capture['landed'][j],info['physical_legal'][j],age-task.dt+alpha*task.dt,
            *[vectors[k] for k in xyzcols]]))
    j=done.nonzero().flatten()
    if len(j):
        hitflag=(task.ball_outcomes[:,0]|info['physical_hit'])[j]
        legalflag=(task.ball_outcomes[:,1]|info['physical_legal'])[j]
        done_batches.append(stack([j,task.flight_serial[j],raw[task.row[j]],task.family[j],task.causal_active[j],
            task.has_teacher[task.row[j]],task.notice[j],hitflag,legalflag]))
    return base_observe(s,tape,reward,info,terminated,truncated)
task.observe=observe
with torch.inference_mode():
    for start in range(0,args.ticks,100):
        runner.collect(min(100,args.ticks-start),learn=False)
        if start%500==0:print('ticks',start+min(100,args.ticks-start),'completed',sum(len(x) for x in done_batches),flush=True)
metrics=task.metrics()
def pack(batches,cols):
    arr=np.concatenate(batches)
    assert arr.shape[1]==len(cols)
    return {(int(x[0]),int(x[1])):dict(zip(cols,x)) for x in arr}
done=pack(done_batches,cols_done)
hits=pack(hit_batches,cols_hit)
assert len(done)==sum(map(len,done_batches)) and len(hits)==sum(map(len,hit_batches))
assert int(metrics['task/physical_attempts'])==len(done)
def write(name,cols,records):
    with (args.out/name).open('w',newline='') as f:
        wr=csv.DictWriter(f,cols,lineterminator='\n')
        wr.writeheader()
        wr.writerows(records)
for key,shot in done.items():
    assert bool(shot['mesh_proxy_contact'])==(key in hits)
    assert (key in hits and bool(hits[key]['training_legal']))==bool(shot['training_legal'])
for source in ('ft48','stream'):
    for i,name in enumerate(mixed_six.NAMES):
        group=[r for r in done.values() if int(r['family'])==i and bool(r['stream'])==(source=='stream')]
        for m,col in [('attempts',None),('contacts','mesh_proxy_contact'),('legal_returns','training_legal')]:
            assert int(metrics[source+'/'+name+'/'+m])==(len(group) if col is None else sum(int(r[col]) for r in group))
write('completed_shots.csv',cols_done,done.values())
hit_extra=[k for k in cols_hit if k not in cols_done]
write('impact_states.csv',cols_done+hit_extra,[{**v,**hits[k]} for k,v in done.items() if k in hits])
print('verified',len(done),'completed balls',sum(int(r['mesh_proxy_contact']) for r in done.values()),'contacts',flush=True)

np.savez_compressed(args.out/'ft48_motion.npz', poses=np.stack(pose_history),windows=np.concatenate(window_history))
