"""Diagnostic plotting helpers. Match each benchmark's ball solver and stop at table height."""
import csv
from pathlib import Path
import numpy as np
CENTER_Y=-.34
NET=1.95
FAR=3.32
EDGE=.58
HEIGHT=.78
NET_TOP=.76+.1525+.02
HALFW=.7625
def rows(path):
    with Path(path).open() as f:return list(csv.DictReader(f))
def write_rows(path,values):
    with Path(path).open('w',newline='') as f:
        writer=csv.DictWriter(f,list(values[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(values)
def flight(point,velocity,spin,training=False):
    dt=.03 if training else .002
    mag=.003992791 if training else .00379260504480258
    p=np.asarray(point).astype(float)
    v=np.asarray(velocity).astype(float)
    s=np.asarray(spin).astype(float)
    def acc(v):
        return [0,0,-9.81]-.12453915600992894*np.linalg.norm(v)*v+mag*np.cross(s,v)
    xyz=[p];ts=[0.];net=None;land=False
    for step in range(36 if training else 600):
        a=acc(v+.5*dt*acc(v))
        v1=v+dt*a;p1=p+.5*dt*(v+v1)
        if p[0]<NET<=p1[0] and net is None:
            frac=(NET-p[0])/(p1[0]-p[0])
            net=((step+frac)*dt,p+frac*(p1-p))
        if ((p[2]>=HEIGHT and p1[2]<HEIGHT) if not training else (p1[2]<=HEIGHT and v1[2]<0)):
            if training:
                tau=np.clip((-v[2]-np.sqrt(max(0.,v[2]**2-2*a[2]*max(0.,p[2]-HEIGHT))))/a[2],0,dt)
                last=p+v*tau+.5*a*tau*tau
            else:
                tau=dt*(p[2]-HEIGHT)/(p[2]-p1[2])
                last=p+(tau/dt)*(p1-p)
            last[2]=HEIGHT
            xyz.append(last);ts.append(step*dt+tau);land=True
            break
        xyz.append(p1);ts.append((step+1)*dt);p,v=p1,v1
    xyz=np.array(xyz)
    clearance=net[1][2]-NET_TOP if net is not None else -1.
    good=bool(land and clearance>0 and NET<xyz[-1,0]<FAR and abs(xyz[-1,1]-CENTER_Y)<HALFW)
    if good: fault='legal'
    elif velocity[0]<=0: fault='backward'
    elif net is None: fault='short_of_net'
    elif clearance<=0: fault='net_too_low'
    elif not land: fault='no_landing'
    elif xyz[-1,0]<=NET:fault='short_after_net'
    elif xyz[-1,0]>=FAR:fault='long'
    else:fault='wide'
    return np.array(ts),xyz,net,good,fault
def num(r,k):return float(r[k])
def vec(r,prefix):return np.asarray([num(r,prefix+'_'+a) for a in 'xyz'])
def ikey(r):return int(float(r['env'])),int(float(r['serial']))
