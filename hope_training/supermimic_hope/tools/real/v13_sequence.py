"""Second pass for backhand teachers. No policy routing or test-set inputs.

Try to follow the wrist branch visible at hand lock. Independently constrain
face yaw before impact. Compare the first mesh collision with the old teacher
and retain the original on failure. All parameters remain offline labels.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from supermimic_hope.core.ft48_v12 import read_part
from supermimic_hope.core.ft48_v13 import ASSETS, latch
from v13_teachers import engines, constrained_rates, v
from v13_approach import WINDOW, angles, run_step
from v13_wrist import fit_set

BACKHANDS = (1, 3, 5)


def yaw(normal, target):
    # Signed horizontal error, wrapped even at the -pi/pi seam.
    x, y = normal[..., 0], normal[..., 1]
    a, b = target[..., 0], target[..., 1]
    return np.degrees(np.arctan2(a*y-b*x, a*x+b*y))


def unit(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    if not (np.isfinite(n) & (n>1.e-7)).all():
        raise ValueError("Invalid direction")
    return x/n


def pose_stats(clock, f, params, goal):
    state = clock.adapted(f, params, v.STRIKE_FRAME+WINDOW).reshape(-1,75)
    body = clock.task.kin(state)
    p, vel, n = clock.task.racket(body, -torch.ones(len(state)))
    wrist = (body[0][:,clock.task.wrist]-p).reshape(-1,4,3).numpy()
    omega = body[2][:,clock.task.wrist].reshape(-1,4,3).norm(dim=2).numpy()
    normal = n.reshape(-1,4,3).numpy().astype(float)
    normal = unit(normal)
    angle = angles(normal,goal)
    dy = yaw(normal,goal[:,None])
    return dict(wrist=wrist[:,-1], normal=normal, speed=vel.reshape(-1,4,3)[:,-1].numpy(),
                omega=omega[:,-1], turn=omega.max(1), angle=angle, yaw=dy)


def visible_pose(clock, seeds, f, first):
    # Use only the current public observation. Retry failed NN fits using
    # alternative training seeds, never the final packet or the incoming ball.
    xyz = np.c_[np.full(len(first),.58), first[:,:2]].astype('f4')
    cmd = first[:,2:]
    def attempt(idx, k):
        i,p,pose,vel = fit_set(clock,seeds,f,xyz[idx],cmd[idx],k)
        ok = pose & vel & clock.check_limits(f,p) & (np.abs(p[:,10:]).max(1)<=10.00001)
        return i,p,ok
    _, p,ok = attempt(np.arange(len(cmd)),1)
    retry = np.flatnonzero(~ok)
    if len(retry):
        k=12
        i,candidates,valid = attempt(retry,k)
        s=pose_stats(clock,f,candidates,unit(cmd[retry][i].astype(float)))
        score = (s['angle'][:,0]+.5*np.abs(s['yaw'][:,0])+s['turn']
                 +np.linalg.norm(candidates[:,:10],axis=1))
        best = np.argmin(np.where(valid,score,np.inf).reshape(-1,k),axis=1)+k*np.arange(len(retry))
        ok[retry] = valid[best]
        p[retry[ok[retry]]] = candidates[best[ok[retry]]]
    return p,ok


def refit_pose(clock,f,xyz,cmd,seed,wrist,strength):
    base = clock.base[f,v.STRIKE_FRAME]
    lo = np.maximum(-v.CAP,np.asarray(v.a3.QDES_LO)[v.ADAPTED]-base[13+v.ADAPTED])
    hi = np.minimum(v.CAP,np.asarray(v.a3.QDES_HI)[v.ADAPTED]-base[13+v.ADAPTED])
    r = clock.native.fit_grip(base,xyz,cmd,seed[:,:10],np.stack([lo,hi]),wrist,strength)
    constrained_rates(r,clock,f)
    params = r[:,:17].astype('f4')
    ok = ((r[:,17]<=.04)&(r[:,18]>=.985)&(r[:,19]<=.32)
          &(np.abs(params[:,10:]).max(1)<=10.00001)&clock.check_limits(f,params))
    return params,ok


def impact(clock,f,params,questions,cmd):
    m=clock.native.mesh(clock.mesh_grids[f],params,questions,-1)
    valid=m[:,0]==1
    n=m[:,10:13]
    err=np.degrees(np.arccos((n*unit(cmd.astype(float))).sum(1).clip(-1,1)))
    speed=np.linalg.norm(m[:,7:10]-cmd,axis=1)
    return np.column_stack((valid,err,yaw(n,cmd),speed,m[:,13]*1000))


def guard(new,old):
    # Never introduce a wrong-side, hand-first or edge collision. Bound
    # first-contact deterioration independently from nominal strike tracking.
    return ((new[:,0]==1)&(old[:,0]==1)&(new[:,1]<=old[:,1]+.20)
            &(np.abs(new[:,2])<=np.abs(old[:,2])+.20)&(new[:,3]<=old[:,3]+.025)
            &(np.abs(new[:,4])<=np.abs(old[:,4])+2.001))


def acceleration(clock,f,prm):
    qd=clock.gate_vel[f].numpy()
    da=np.diff(qd,axis=0)*100.
    val = da[None,:,:10]+prm[:,None,:10]*da[None,:,10,None]
    val[:,:,3:]+=prm[:,None,10:]*da[None,:,11,None]
    return np.abs(val).max((1,2))


def solve(clock,seeds,f,xyz,cmd,questions,notice,original,first):
    # The public branch and terminal teacher are separate. Never feed a final
    # normal, teacher ID, or privileged correction into the actor.
    goal=unit(cmd.astype(float))
    early,ok=visible_pose(clock,seeds,f,first)
    anchor=pose_stats(clock,f,early,unit(first[:,2:].astype(float)))['wrist']
    base=pose_stats(clock,f,original,goal)
    base_d=np.linalg.norm(base['wrist']-anchor,axis=1)
    old_impact=impact(clock,f,original,questions,cmd)
    acc=acceleration(clock,f,original)
    out=original.copy()
    latest=old_impact.copy()
    winner=np.zeros(len(out),dtype='i4')
    best=np.zeros(len(out))
    def consider(idx,p,kind):
        if not len(idx):return
        s=pose_stats(clock,f,p,goal[idx])
        angular_change=base['angle'][idx]-s['angle']
        lateral_change=np.abs(base['yaw'][idx])-np.abs(s['yaw'])
        improvement=base_d[idx]-np.linalg.norm(s['wrist']-anchor[idx],axis=1)
        base_z=np.abs(base['wrist'][idx,2]-anchor[idx,2])
        new_z=np.abs(s['wrist'][:,2]-anchor[idx,2])
        wrist_fit=kind>=3
        # Constrain pose, motion, approach yaw and acceleration before the
        # expensive mesh and physical-return gates. Unchanged is always allowed.
        valid=((angular_change>=np.array([-.25,-.25,-.20,-.20])).all(1)
               &(lateral_change>=np.array([-.25,-.25,-.20,-.20])).all(1)
               &(s['omega']<=base['omega'][idx]+.01)
               &(s['turn']<=base['turn'][idx]+.1)
               &(np.linalg.norm(s['speed']-cmd[idx],axis=1)
                 <=np.linalg.norm(base['speed'][idx]-cmd[idx],axis=1)+(.03 if wrist_fit else .001))
               &(acceleration(clock,f,p)<=1.10*acc[idx]+.25))
        if wrist_fit:
            valid &= (ok[idx]&(improvement>=.03)&(new_z<=base_z+.005))
        else:
            valid &= (angular_change[:,0]>=2.) | (lateral_change[:,0]>=2.)
        benefit=(angular_change[:,0]+.6*angular_change[:,1]+lateral_change[:,0]
                 +.6*lateral_change[:,1]+120.*improvement)
        valid &= benefit>best[idx]
        j=np.flatnonzero(valid)
        if not len(j):return
        ids=idx[j]
        result=impact(clock,f,p[j],questions[ids],cmd[ids])
        fine=guard(result,old_impact[ids])
        if not fine.any():return
        ids,j,result=ids[fine],j[fine],result[fine]
        pose,vel=clock.exact_pose(f,p[j],questions[ids],cmd[ids])
        grade,_=clock.grade(f,p[j],questions[ids],cmd[ids],notice[ids],pose,vel)
        good=grade==v.PASS
        out[ids[good]]=p[j[good]]
        latest[ids[good]]=result[good]
        winner[ids[good]]=kind
        best[ids[good]]=benefit[j[good]]

    def approach(idx,p):
        s=pose_stats(clock,f,p,goal[idx])
        return run_step(clock,p,s['normal'],s['speed'],goal[idx],f,yaw_weight=2.)
    ids=np.flatnonzero((base['angle'][:,0]>15)|(np.abs(base['yaw'][:,0])>10))
    if len(ids):
        proposal=approach(ids,original[ids])
        consider(ids,proposal,1)
        retry=winner[ids]==0
        consider(ids[retry],.5*(proposal[retry]+original[ids[retry]]),2)
    ids=np.flatnonzero(ok&(base_d>.10))
    if len(ids):
        for j,(source,weight) in enumerate(((early,.8),(original,.6),(early,.22))):
            fit,usable=refit_pose(clock,f,xyz[ids],cmd[ids],source[ids],anchor[ids],weight)
            if not usable.any():continue
            ii,fit=ids[usable],fit[usable]
            consider(ii,fit,3+2*j)
            consider(ii,approach(ii,fit),4+2*j)
    new=pose_stats(clock,f,out,goal)
    stats=dict(kind=winner,early_ok=ok.astype(int),early_z=anchor[:,2]*100,old_z=base['wrist'][:,2]*100,
               new_z=new['wrist'][:,2]*100,old_dist=base_d*100,
               new_dist=np.linalg.norm(new['wrist']-anchor,axis=1)*100,
               old_acc=acc,new_acc=acceleration(clock,f,out))
    for label,s,m in [('old',base,old_impact),('new',new,latest)]:
        for i,t in enumerate((100,60,20,0)):
            stats[label+f'_face{t}']=s['angle'][:,i]
            stats[label+f'_yaw{t}']=s['yaw'][:,i]
        stats[label+'_omega']=s['omega']
        for j,key in enumerate(('blade','impact_deg','impact_yaw','impact_speed','impact_ms')):
            stats[label+'_'+key]=m[:,j]
    return out,stats


def run(out,build,threads,start,step,limit):
    out.mkdir(parents=True,exist_ok=True)
    build.mkdir(parents=True,exist_ok=True)
    clock,seeds,eng=engines(build,threads)
    manifest=json.loads((ASSETS/'v12_bank.json').read_text())
    for name,sha in list(manifest['files'].items())[start::step]:
        rows,styles,params=[],[],[]
        with (out/(name+'.csv')).open('x',newline='') as fd:
            writer=None
            for split in ('train','heldout'):
                d=read_part(ASSETS/name,sha,split)
                idx,first,_=latch(d['tables'][:,0],clock.dt)
                for home,solver in eng.items():
                    clock.table_y,clock.native=home,solver
                    for f in BACKHANDS:
                        eligible=(d['center']==np.float32(home))&(idx>=0)&(d['codes'][:,0]==f)&(first[:,8]<0)
                        use=np.flatnonzero(eligible)
                        for off in range(0,len(use),256):
                            ids=use[off:off+256]
                            original=d['parameters'][ids,f]
                            q=np.column_stack((d['pos'][ids],d['incoming'][ids],d['contact_offset'][ids]))
                            new,stats=solve(clock,seeds,f,d['pos'][ids],d['cmd'][ids],q,d['notice'][ids],original,first[ids,1:6])
                            changed=stats['kind']>0
                            assert np.array_equal((original!=new).any(1),changed)
                            rows.extend(d['row'][ids][changed])
                            params.extend(new[changed])
                            styles.extend([f]*int(changed.sum()))
                            if writer is None:
                                writer=csv.writer(fd)
                                writer.writerow(['row','split','home','style','R','Z',*stats])
                            for k,i in enumerate(ids):
                                writer.writerow([d['row'][i],split,home,f+1,-100*first[i,1],100*first[i,2],
                                                 *(x[k] for x in stats.values())])
                            if limit:
                                print('sample only',f+1,len(ids),changed.sum(),(stats['kind']>=3).sum(),flush=True)
                                break
        if not limit:
            v.atomic_npz(out/name,row=np.array(rows,dtype='i8'),family=np.array(styles,dtype='i1'),
                         params=np.array(params,dtype='f4').reshape(-1,17),source_sha256=sha)
        print(name,len(rows),flush=True)
        if limit:return


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('build',type=Path)
    p.add_argument('--threads',type=int,default=5)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--step',type=int,default=1)
    p.add_argument('--sample',action='store_true')
    args=p.parse_args()
    if not (args.threads>0 and 0<=args.start<args.step):p.error('Invalid worker arguments')
    run(args.out,args.build,args.threads,args.start,args.step,args.sample)
