"""Select verified replay examples and reconstruct the ball tracks used by the corresponding scorer."""
from pathlib import Path
import argparse,sys
import numpy as np
from replay_geometry import *
p=argparse.ArgumentParser();p.add_argument('pkg',type=Path);args=p.parse_args()
root=Path(__file__).resolve().parent; dest=root/'clips';dest.mkdir(exist_ok=True)
sys.path[:0]=[str(args.pkg),str(args.pkg/'tools/real')]
from causal_bank import camera_tracks,HOME_Y,TOP
from supermimic_hope.core import mixed_six as six
def infoangle(n,cmd):
    face=n if n@cmd>=0 else -n
    return face/np.linalg.norm(face),cmd/np.linalg.norm(cmd)
def merge_track(tin,pin,tout,pout):
    return np.r_[tin,tout],np.concatenate([pin,pout])
def save(prefix,index,fam,rid,poses,tp,ball,tb,contact,fault,th,lead,normal,want,extra=''):
    name=f'{prefix}_{index:02d}'
    np.savez_compressed(dest/(name+'.npz'),family=fam,row=rid,poses=poses,tp=tp,ball=ball,tb=tb,
        contact=contact,fault=fault,th=th,lead=lead,normal=normal,want=want,extra=extra)
    refs.append(dict(clip=name,source=prefix,row=rid,family=fam,fault=fault,contact=int(contact),detail=extra))
ref=rows(root/'heldout_by_ball.csv');z=np.load(root/'heldout_motion.npz');ext=np.load(root/'heldout_extended.npz')
base=Path(six.BASE/'physical_tuple_bank.npz');refs=[]
with np.load(six.FT48) as b: offset=len(b['qualified'])
with six.flight_archive('heldout') as bank:
    truth={int(i)+offset:t for i,t in zip(bank['rows'],bank['truth'])}
    edge={int(i)+offset:bool(e) for i,e in zip(bank['rows'],bank['edge_generated'])}
poses0=z['pose'];poses1=ext['pose'];err=np.abs(poses1[:,:poses0.shape[1]]-poses0).max(axis=(1,2))
chosen=[]
for kind in (0,2,4,1,5,3,-2,-3,-1):
    opts=[]
    for j,r in enumerate(ref):
        rid=int(r['row'])
        if edge[rid] or err[j]>=.00012:continue
        if kind>=0:
            if int(r['locked_stroke'])!=kind+1 or int(r['family'])!=kind or not int(r['legal']) or not ext['legal'][j]:continue
            if abs(ext['t_hit'][j]-z['t_hit'][j])>.0011 or np.linalg.norm(ext['xy'][j]-z['xy'][j])>.001:continue
        elif kind in (-2,-3):
            desired='wide' if kind==-2 else 'short_of_net'
            if r['true_hand']!='forehand' or r['fault']!=desired or not ext['contact'][j] or ext['legal'][j]:continue
            if int(r['locked_stroke'])!=int(r['family'])+1:continue
            if abs(ext['t_hit'][j]-z['t_hit'][j])>.0011 or np.linalg.norm(ext['xy'][j]-z['xy'][j])>.001:continue
        elif r['true_hand']!='forehand' or r['first_lead_s'] or int(r['contact']) or ext['contact'][j]:continue
        opts.append(j)
    assert opts,kind
    chosen.append(min(opts,key=lambda j:err[j]))
ids=np.array([int(ref[i]['row'])-offset for i in chosen])
with np.load(base) as b:
    pos=b['physics_initial_position'][ids].astype(float)
    pos[:,0]-=b['target_position_offset'][ids,0]
    pos[:,1]+=HOME_Y;pos[:,2]-=TOP
    vel=b['physics_initial_velocity'][ids].astype(float);spin=b['physics_initial_spin'][ids].astype(float)
tracks,true,_=camera_tracks(pos,vel,spin,0.,37+1)
for count,i in enumerate(chosen):
    r=ref[i];rid=int(r['row'])
    np.testing.assert_allclose(true[count],truth[rid],atol=1e-7)
    xyz=tracks[count]+[.58,-HOME_Y,TOP]
    t=np.arange(len(xyz))/300-round(true[count,0]/.02)*.02
    hit=bool(ext['contact'][i]); th=float(ext['t_hit'][i]) if hit else float(ext['arrival'][i])
    fam=int(r['family'])
    if hit:
        tf,path,net,ok,reason=flight(ext['point'][i],ext['vout'][i],ext['wout'][i])
        assert ok==bool(int(r['legal'])) and reason==r['fault'] and np.linalg.norm(path[-1,:2]-ext['xy'][i])<.00001
        # The mesh uses the local flight approximation only in the last 75 ms.
        # Reconcile it with the physical incoming track at the actual contact sample.
        before=t<th-.0001
        tb,ball=merge_track(t[before],xyz[before],tf+th,path)
        normal,want=infoangle(ext['normal'][i],ext['cmd'][i])
    else:
        valid=(t<=th+.14)
        where=np.flatnonzero((t>th)&(xyz[:,2]<.15))
        if len(where):valid=valid&(t<=t[where[0]])
        tb,ball=t[valid],xyz[valid];normal=want=np.zeros(3);reason='no_packet'
    save('heldout',count,fam,rid,poses1[i],(np.arange(poses1.shape[1])-60)*.02,ball,tb,hit,reason,th,
         float(r['first_lead_s']) if r['first_lead_s'] else np.nan,normal,want)
ft=rows(root/'ft48_balls.csv');imp={ikey(r):r for r in rows(root/'impact_states.csv') if num(r,'stream')==0}
hist=np.load(root/'ft48_motion.npz')['poses']
for count,(fam,fault) in enumerate([(0,'outside_blade'),(2,'short_of_net'),(4,'wide'),(0,'legal')]):
    candidates=[]
    for r in ft:
        j,s=ikey(r)
        if int(r['family'])!=fam or r['fault']!=fault or j>=hist.shape[1]:continue
        field=hist[:,j];field=field[field[:,0]==s]
        if len(field)<18:continue
        _,index=np.unique(field[:,1],return_index=True);field=field[index]
        if field[0,1]>48 or field[-1,1]<68 or (np.diff(field[:,1])!=1).any():continue
        key=abs(num(r,'min_cross_radius_m')-.137) if fault=='outside_blade' else abs(num(r,'horizontal_face_error_deg')-(9 if fault=='legal' else 34))
        candidates.append((key,r,field))
    assert candidates,(fam,fault)
    _,r,field=min(candidates,key=lambda c:c[0])
    j,s=ikey(r);tp=(field[:,1]-60)*.02;poses=field[:,2:40]
    center,v,spin=(field[0,40:43],field[0,43:46],field[0,46:49])
    hit=bool(int(r['contact']));m=imp.get((j,s));th=num(m,'impact_clock_s') if hit else 0.
    a=-.124539156*np.linalg.norm(v)*v+.003992791*np.cross(spin,v)-[0,0,9.81]
    tin=np.arange(-.10,th if hit else .1001,.002)
    pin=center+tin[:,None]*v+.5*tin[:,None]**2*a
    if hit:
        tf,path,net,ok,reason=flight(vec(m,'point'),vec(m,'vout'),vec(m,'wout'),training=True)
        assert ok==bool(int(r['legal'])) and np.linalg.norm(path[-1,:2]-[num(m,'landing_x'),num(m,'landing_y')])<.0001
        tb,ball=merge_track(tin,pin,th+tf,path)
        normal,want=infoangle(vec(m,'normal'),vec(m,'cmd'))
        extra=f"触拍时拍面水平角偏差 {num(r,'horizontal_face_error_deg'):+.1f}°"
    else:
        tb,ball=tin,pin;normal=want=np.zeros(3)
        extra=f"球心到拍心 {100*num(r,'min_cross_radius_m'):.1f} cm，判定半径 8.5 cm"
    save('ft48',count,fam,int(r['row']),poses,tp,ball,tb,hit,fault,th,np.nan,normal,want,extra)
write_rows(root/'video_examples.csv',refs)
print([(r['clip'],r['row'],r['fault']) for r in refs])
