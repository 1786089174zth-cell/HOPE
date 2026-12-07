"""Replay each six-stroke reference twice, using the same reward function as the run."""
import csv, json, sys
from pathlib import Path
import numpy as np
import torch
pkg, run, out = map(Path,sys.argv[1:])
sys.path.insert(0,str(pkg));sys.path.insert(0,str(pkg/'tools/supergate'))
import train
from evaluate import from_dict
from supermimic_hope.core.trainer import TrainCfg,FourStrokeTask,WarpSim
from supermimic_hope.core.task import STRIKE_FRAME

@torch.no_grad()
def main():
    cfg=from_dict(TrainCfg,json.loads((run/'config.json').read_text()))
    sim=WarpSim(192,cfg.device,cfg.sim,seed=17)
    task=FourStrokeTask(sim,cfg.task,seed=17)
    rng=np.random.default_rng(137)
    row=np.concatenate([rng.choice(t.cpu().numpy(),32,replace=False) for t in task.teacher_pools])
    ids=torch.arange(192,device=cfg.device)
    task.reset(ids)
    task.row[:]=torch.tensor(row,device=cfg.device)
    task.family[:]=task.q_family[task.row]
    task.causal_active.zero_()
    task.hold.zero_();task.jit_pos.zero_();task.jit_vel.zero_()
    zero=torch.zeros_like(task.q0)
    rows=[]
    keys=('landing','return_velocity','racket_velocity','racket_normal','racket_position','racket_blade','causal_return')
    for displacement in (0.,.2):
        previous=None
        hit=torch.zeros_like(ids,dtype=torch.bool);legal=hit.clone()
        for k in range(STRIKE_FRAME-7,STRIKE_FRAME+7):
            task.k.fill_(k);task._tape=None
            tape=task.tape()
            state=tape['ref'].clone()
            state[:,1]+=displacement
            if previous is not None:
                _, info=task.reward(state,zero,zero,tape,detail=True,s_prev=previous,q_exec=state[:,13:44])
                hit|=info['physical_hit'];legal|=info['physical_legal']
                if k==STRIKE_FRAME:
                    center_error=info['racket_pos_err'].cpu().numpy()
                    values={key:info['terms'][key].cpu().numpy() for key in keys}
            previous=state
        for j,bank_row in enumerate(row):
            rows.append(dict(raw_ft48=int(task.raw_bank_rows[bank_row]),style=int(task.family[j])+1,
                             shift_y_m=displacement,contact=int(hit[j]),legal=int(legal[j]),racket_error_m=center_error[j],
                             **{k:values[k][j] for k in keys}))
        print('shift y',displacement,'contact',int(hit.sum()),'legal',int(legal.sum()),
              'median geometry error',np.median(center_error),'median reward at strike',{k:float(np.median(v)) for k,v in values.items()},flush=True)
    with (out/'shifted_teacher_rewards.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
main()
