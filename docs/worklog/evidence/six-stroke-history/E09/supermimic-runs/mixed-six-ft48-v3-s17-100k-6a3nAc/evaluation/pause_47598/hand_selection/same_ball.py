"""Paired evaluation of alternate stroke commands for fixed FT48 rows. Training weights remain frozen."""
import argparse
import csv
import sys
from pathlib import Path
import numpy as np
import torch

parser=argparse.ArgumentParser()
for arg in ('package','checkpoint','evaluation','out'):
    parser.add_argument(arg,type=Path)
args=parser.parse_args()
sys.path[:0]=[str(args.package),str(args.package/'tools/supergate')]
import train
from evaluate import from_dict
from check_window_landing import score
from supermimic_hope.core import mixed_six
from supermimic_hope.core.nets import Actor
from supermimic_hope.core.task import STRIKE_FRAME
from supermimic_hope.core.trainer import TrainCfg, FourStrokeTask, WarpSim

def read(path):
    with path.open() as f:return list(csv.DictReader(f))
def write(path,data):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(data)
@torch.inference_mode()
def main():
    with np.load(mixed_six.FT48) as bank:
        original=bank['family']
    examples=[int(r['row']) for r in read(args.evaluation/'video_examples.csv') if r['source']=='ft48']
    band=sorted({int(r['row']) for r in read(args.evaluation/'ft48_balls.csv')
                 if r['hand']=='forehand' and original[int(r['row'])]%2==1})
    groups=[f'video_{j+1}' for _ in range(24) for j in range(len(examples))]+['disputed_band']*len(band)
    rows=np.array(examples*24+band)
    num=len(rows)
    payload=torch.load(args.checkpoint,map_location='cpu',weights_only=False,mmap=True)
    config=from_dict(TrainCfg,payload['config']);config.task.stand_probability=1.
    seed=751; torch.manual_seed(seed)
    sim=WarpSim(num,config.device,config.sim,seed=seed)
    task=FourStrokeTask(sim,config.task,seed=seed);task.set_training_iteration(payload['iteration'])
    actor=Actor(config.frames,config.actor_hidden,task.active,architecture=config.actor_architecture,amp=config.amp).to(config.device)
    actor.load_state_dict(payload['actor']);actor.eval();del payload
    ids=torch.arange(num,device=config.device)
    ix=np.searchsorted(task.raw_bank_rows,rows)
    np.testing.assert_array_equal(task.raw_bank_rows[ix],rows)
    ix=torch.tensor(ix,device=config.device)
    task.reset(ids)
    task.row[:]=ix;task.family[:]=task.q_family[ix]
    task.jit_pos.zero_();task.jit_vel.zero_();task.causal_active.zero_();task.causal_pose.fill_(-1)
    task.entry.fill_(-1);task.k.zero_();task.hold.fill_(1);task.since_stand.fill_(1000);task._tape=None
    def step(prev,hist,qprev,alt=None):
        tape=task.tape()
        if alt is not None:
            code=tape['hand_locked']
            tape={**tape,'hand_locked':torch.where(code>0,alt+1,code)}
        obs=task.frame(sim.state(),prev,tape,noise=False)
        hist=obs[:,None].repeat(1,config.frames,1) if hist is None else torch.cat((hist[:,1:],obs[:,None]),dim=1)
        act=actor(hist);q=task.qdes(act)
        sim.step(torch.where(task.delay[:,None],qprev,q))
        return act,hist,q
    a=torch.zeros_like(task.q0);q=task.q0.clone();hist=None
    for _ in range(48):a,hist,q=step(a,hist,q)
    start=sim.state().clone();h0=hist.clone();q0=q.clone();a0=a.clone()
    task.notice[:]=torch.round(task.q_lead[ix]/task.dt)*task.dt
    lead=(task.notice/task.dt).round().long()
    results=[];stats=[]
    for name,f in [('assigned',None),('standing_BH',1),('stepping_BH',3),('left_load_BH',5),('repeat_assigned',None)]:
        sim.set_state(ids,start)
        torch.testing.assert_close(sim.state(),start,rtol=0,atol=0)
        a,hist,q=a0.clone(),h0.clone(),q0.clone();states=[]
        alt=torch.full_like(task.family,f) if f is not None else None
        for tick in range(STRIKE_FRAME+6):
            task.k.fill_(tick);task.hold[:]=((STRIKE_FRAME-tick)>lead).long();task._tape=None
            if tick>=STRIKE_FRAME-5:states.append(sim.state().cpu().numpy().copy())
            if tick<STRIKE_FRAME+5:a,hist,q=step(a,hist,q,alt)
        mesh=dict(touch=np.zeros((num,1),bool),touch_time=np.full((num,1),np.nan))
        score(np.arange(-5,6)*task.dt,np.stack(states,axis=1),task.family.cpu().numpy(),task.q_pos[ix].cpu().numpy(),task.q_vin[ix].cpu().numpy(),task.q_spin[ix].cpu().numpy(),np.array([0.]),1.95,mesh_result=mesh,table_y=-.34)
        hits,legal=mesh['touch'][:,0],mesh['legal'][:,0]
        for k in range(num):
            results.append(dict(group=groups[k],trial=k,row=rows[k],command=name,contact=int(hits[k]),legal=int(legal[k])))
        for group in dict.fromkeys(groups):
            use=np.array(groups)==group
            stats.append(dict(group=group,command=name,trials=int(use.sum()),contact=int(hits[use].sum()),legal=int(legal[use].sum())))
        print(name,[(x['group'],x['trials'],x['contact'],x['legal']) for x in stats if x['command']==name],flush=True)
    write(args.out/'same_ball_trials.csv',results);write(args.out/'same_ball_summary.csv',stats)
    kept=[r for r in results if r['command']=='assigned']
    rerun=[r for r in results if r['command']=='repeat_assigned']
    print('repeat differences',sum(a['contact']!=b['contact'] for a,b in zip(kept,rerun)),sum(a['legal']!=b['legal'] for a,b in zip(kept,rerun)),flush=True)
main()
