"""Generate fresh regulation-side incoming launches without sampling either run's question rows."""
from pathlib import Path
import csv, json, sys, subprocess
import numpy as np
pkg, binary, out=map(Path,sys.argv[1:])
sys.path.insert(0,str(pkg));sys.path.insert(0,str(pkg/'tools/real'))
from causal_bank import camera_tracks, replay_command, HOME_Y
from supermimic_hope.core import mixed_six
seed=92731
rng=np.random.default_rng(seed)
contract=json.loads((mixed_six.ASSETS/'contract.json').read_text())
groups=[[] for _ in range(6)]
names=['launch_x','launch_y','launch_z','launch_vx','launch_vy','launch_vz','launch_wx','launch_wy','launch_wz',
       'arrival','x','y','z','incoming_vx','incoming_vy','incoming_vz','spin_x','spin_y','spin_z',
       'cmd_vx','cmd_vy','cmd_vz']
for batch in range(80):
    n=768
    p=rng.uniform([1.8,-1.42,.29],[2.70,-.16,.70],(n,3))
    v=rng.uniform([-4.20,-.90,.9],[-2.65,1.2,2.6],(n,3))
    w=rng.uniform(-55,55,(n,3))
    track,t,inc=camera_tracks(p,v,w,0,seed+batch)
    x,y,z=track.transpose(2,0,1)
    net=np.argmax(x<=1.37,axis=1)
    ix=np.arange(n)
    above=(z[ix,net]>.1525+.02)&(y[ix,net]>=-1.525)&(y[ix,net]<=0)
    dz=np.diff(z,axis=1)
    bounce=(dz[:,:-1]<0)&(dz[:,1:]>0)&(z[:,1:-1]<.03)
    once=(bounce&(x[:,1:-1]>.0)&(x[:,1:-1]<1.37)).sum(1)==1
    ry=t[:,2]-HOME_Y
    f=mixed_six.styles(ry)
    rz=t[:,3]+.76
    keep=np.flatnonzero(above&once&(t[:,0]>=.80)&(t[:,0]<=1.18)&(ry>-.92)&(ry<.66)&(rz>=.85)&(rz<=1.35))
    if not len(keep):continue
    data=np.ascontiguousarray(np.column_stack((t[keep,1:],inc[keep])),dtype=np.float64)
    raw=subprocess.run(replay_command(binary,'score-truth'),input=data.tobytes(),capture_output=True,check=True)
    cmd=np.frombuffer(raw.stdout,np.float64).reshape(-1,4)
    for s,i in enumerate(keep):
        k=int(f[i])
        if len(groups[k])>=32 or cmd[s,0]!=1 or not np.isfinite(cmd[s,1:]).all():continue
        lohi=np.array(contract['velocity_support'][int(k%2)]).reshape(3,2)
        if np.any((cmd[s,1:]<lohi[:,0])|(cmd[s,1:]>lohi[:,1])):continue
        vals=np.r_[p[i],v[i],w[i],t[i,0],.58,ry[i],rz[i],inc[i],cmd[s,1:]]
        groups[k].append(dict(launch_id=batch*n+i,style=k+1,**dict(zip(names,vals))))
    if min(map(len,groups))>=32:break
assert list(map(len,groups))==[32]*6, list(map(len,groups))
rows=[r for g in groups for r in g]
with (out/'fresh_launches.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
print('Fresh launches checked', (batch+1)*n, 'retained',len(rows),'seed',seed,flush=True)
