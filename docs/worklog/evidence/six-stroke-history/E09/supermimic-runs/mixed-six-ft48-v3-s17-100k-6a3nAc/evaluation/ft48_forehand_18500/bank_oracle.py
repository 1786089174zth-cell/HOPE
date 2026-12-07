"""Test the unmodified FT48 training rows with an exactly executed command and the training scorer."""
import argparse
import csv
import sys
from pathlib import Path
import numpy as np
import torch
ap=argparse.ArgumentParser()
ap.add_argument('package',type=Path)
ap.add_argument('out',type=Path)
args=ap.parse_args()
sys.path.insert(0,str(args.package))
import train
from supermimic_hope.core import mixed_six as mix,task
bank,_,raw,cert,n_prof,_=mix.load_bank('train',revised=True,early_prepare=True)
pos=bank['target_position_offset'][:n_prof]
vel=bank['target_velocity'][:n_prof]
vin=bank['incoming_velocity'][:n_prof]
spin=bank['incoming_spin'][:n_prof]
lead=bank['time_to_strike'][:n_prof]
fam=mix.styles(pos[:,1])
with np.load(mix.FT48) as src:
    source_legal=src['source_legal'][raw[:n_prof]]
    initial_family=src['family'][raw[:n_prof]]
    side=src['planner_side'][raw[:n_prof]]
out=[]
for start in range(0,n_prof,8192):
    cols=[torch.from_numpy(np.ascontiguousarray(v[start:start+8192])).float() for v in (pos,vel,vin,spin)]
    point,cmd,v,w=cols
    axis=torch.nn.functional.normalize(cmd)
    vo,wo=task.paddle_contact(v,cmd,axis,w,with_spin=True)
    xy,clear,landed=task._masked_landing(point,vo,wo,torch.ones(len(v),dtype=torch.bool),check_net=True)
    good=landed & (clear>0) & (xy[:,0]>1.95) & (xy[:,0]<3.32) & ((xy[:,1]+.34).abs()<.7625)
    out.append(np.column_stack((good,clear,xy)))
test=np.concatenate(out)
rows=[]
for i,label in enumerate(mix.NAMES):
    ids=np.flatnonzero(fam==i)
    taught=cert[ids]
    yz=np.floor((pos[ids,1:]-[-1.,.8])/[.1,.16]).astype(int)
    _,cell,size=np.unique(yz,axis=0,return_inverse=True,return_counts=True)
    weight=.5/(len(size)*size[cell])+.5*taught/taught.sum()
    assert np.isclose(weight.sum(),1.)
    def avg(a):return float(weight@a)
    def median(a):
        order=np.argsort(a)
        return float(a[order[np.searchsorted(weight[order].cumsum(),.5)]])
    rows.append(dict(stroke=label,train_rows=len(ids),teacher_rows=int(taught.sum()),
        ideal_legal_rows=int(test[ids,0].sum()),uniform_row_ideal_legal=float(test[ids,0].mean()),
        training_weighted_ideal_legal=avg(test[ids,0]),training_weighted_source_legal=avg(source_legal[ids]),
        median_lead_s=median(lead[ids]),median_cmd_speed=median(np.linalg.norm(vel[ids],axis=1)),
        median_clearance_m=median(test[ids,1]),teacher_ideal_legal=float(test[ids[taught],0].mean())))
with (args.out/'bank_oracle.csv').open('w',newline='') as f:
    wr=csv.DictWriter(f,list(rows[0]),lineterminator='\n');wr.writeheader();wr.writerows(rows)
for r in rows:print(r['stroke'],r['train_rows'],r['teacher_rows'],round(r['training_weighted_ideal_legal'],4),round(r['median_lead_s'],3))
