"""Check translation invariance of the archived four-stroke reward and actual mesh contacts."""
import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

def mesh(pkg, data):
    sys.path.insert(0, str(pkg))
    sys.path.insert(0, str(pkg / "tools/supergate"))
    import train
    from check_window_landing import score
    z = np.load(data)
    for suffix, shift in (('unshifted', 0.), ('shifted', .20)):
        states = z['states'].copy()
        states[:,:,1] += shift
        n = len(states)
        outcome = dict(touch=np.zeros((n,1), bool), touch_time=np.full((n,1),np.nan))
        score(z['times'], states, z['family'], z['ball'], z['incoming'], z['spin'],
              np.array([0.]), 1.95, mesh_result=outcome, table_y=-.34)
        np.save(data.parent / (suffix + '.npy'), outcome['touch'][:,0])

def reward(pkg, mesh_pkg, run, dest):
    sys.path.insert(0, str(pkg))
    sys.path.insert(0, str(pkg / "tools/supergate"))
    import torch
    import train
    from evaluate import from_dict
    from supermimic_hope.core.trainer import FourStrokeTask, TrainCfg, WarpSim
    from supermimic_hope.core.task import STRIKE_FRAME
    cfg = from_dict(TrainCfg,json.loads((run/'config.json').read_text()))
    with torch.no_grad(), tempfile.TemporaryDirectory() as tmp:
        task = FourStrokeTask(WarpSim(192,cfg.device,cfg.sim,seed=17),cfg.task,seed=17)
        ids = torch.arange(192,device=cfg.device)
        task.reset(ids)
        task._new_question(ids)
        task.hold.zero_()
        states=[]
        values=[]
        zero=torch.zeros_like(task.q0)
        for tick in range(STRIKE_FRAME-5,STRIKE_FRAME+6):
            task.k.fill_(tick)
            task._tape=None
            tape=task.tape()
            state=tape['ref']
            states.append(state.cpu().numpy().copy())
            if tick==STRIKE_FRAME:
                inputs={k:tape[col].cpu().numpy().copy() for k,col in [('ball','tpos'),('incoming','vin'),('spin','spin')]}
                for shift in (0., .20):
                    s=state.clone()
                    s[:,1]+=shift
                    previous=torch.from_numpy(states[-2]).to(cfg.device)
                    previous[:,1]+=shift
                    _,info=task.reward(s,zero,zero,tape,detail=True,s_prev=previous,q_exec=s[:,13:44])
                    values.append({key:info['terms'][key].cpu().numpy().copy() for key in ('landing','racket_position')})
        family=task.family.cpu().numpy()
        path=Path(tmp)/'mesh.npz'
        np.savez(path,**inputs,states=np.stack(states,axis=1),family=family,times=np.arange(-5,6)*task.dt)
        subprocess.run([sys.executable,__file__,'--mesh',str(mesh_pkg),str(path)],check=True)
        rows=[]
        for i,suffix in enumerate(('unshifted','shifted')):
            contact=np.load(Path(tmp)/(suffix+'.npy'))
            for j in range(len(ids)):
                rows.append(dict(sample=j+1,family=int(family[j]),shift_y_m=[0.,.20][i],mesh_contact=int(contact[j]),
                                 landing=float(values[i]['landing'][j]),racket_position=float(values[i]['racket_position'][j])))
            print(suffix, 'contacts',int(contact.sum()),'median rewards',{k:float(np.median(v)) for k,v in values[i].items()})
        print('maximum absolute landing change',float(np.max(abs(values[0]['landing']-values[1]['landing']))))
        with dest.open('w',newline='') as f:
            writer=csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

if __name__=='__main__':
    if sys.argv[1]=='--mesh':
        mesh(*map(Path,sys.argv[2:]))
    else:
        reward(*map(Path,sys.argv[1:]))
