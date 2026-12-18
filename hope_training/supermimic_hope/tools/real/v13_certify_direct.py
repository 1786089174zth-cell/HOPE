"""Verify a complete FT48 direct swing before it can replace a six-clip label."""
import argparse, json, csv
from pathlib import Path
import numpy as np
import torch
from scipy.spatial import cKDTree
from v13_professor import v, Direct, C, ASSETS, FT48, engines, file_sha
from v13_robust import INNER, OUTER, acceptable
from supermimic_hope.core.ft48_direct import curve

def labels(fit,duration,hold):
    roll=fit[:,4]
    ahead=np.where(roll>hold[7+C[4]],v.a3.QDES_HI[C[4]]-roll,roll-v.a3.QDES_LO[C[4]])
    c=1.5*np.clip((.50-ahead)/.25,0,1)*np.clip((abs(roll-hold[7+C[4]])-.4)/.4,0,1)
    return np.column_stack([fit[:,:20],duration,c]).astype('f4')

def motion(lab,seconds,rest):
    kw=[torch.as_tensor(x,dtype=torch.float32) for x in (rest[7+C],v.a3.QDES_LO[C],v.a3.QDES_HI[C])]
    return curve(torch.as_tensor(lab[:,None]),-torch.tensor(seconds,dtype=torch.float32)[None],*kw)

def frames(lab,seconds,hold):
    pos,vel=motion(lab,seconds,hold)
    st=torch.zeros((len(lab),len(seconds),75))
    st[:,:,:7]=torch.as_tensor(hold[:7])
    st[:,:,13:44]=torch.as_tensor(hold[7:])
    st[:,:,13+C]=pos
    st[:,:,44+C]=vel
    return st

def grid(hold,poses):
    g=np.zeros((len(poses),poses.shape[1],40))
    g[:,:,:38]=hold
    g[:,:,7+C]=poses.numpy()
    return g

def stats(clock,states,cmd,sign):
    n=len(cmd)
    b=clock.task.kin(states.flatten(0,1))
    p,u,r=clock.task.racket(b,torch.full((len(b[0]),),float(sign)))
    wrist=(b[0][:,clock.task.wrist]-p).reshape(n,-1,3).numpy()
    face=r.numpy().reshape(n,-1,3).astype(float)
    goal=cmd/np.linalg.norm(cmd,axis=1,keepdims=True)
    angle=np.degrees(np.arccos(np.clip((face*goal[:,None]).sum(2),-1,1)))
    return wrist,angle,p.reshape(n,-1,3).numpy(),u.reshape(n,-1,3).numpy()

def mesh(clock,f,prm,q,notice,g):
    sign=1-2*(f%2)
    hit=clock.native.mesh(g,prm,q,sign)
    c=hit[:,0].astype(np.int8)
    c[(c==1)&(hit[:,13]<-notice-1.e-7)]=6
    j=np.flatnonzero(c==1)
    if len(j):
        a=hit[j]
        tens=lambda x:torch.tensor(x,dtype=torch.double)
        u,w=v.paddle_contact(tens(a[:,4:7]),tens(a[:,7:10]),tens(a[:,10:13]),tens(q[j,6:9]),with_spin=True)
        _,yes=v.fly(a[:,1:4],u.numpy(),w.numpy(),1.95,clock.table_y)
        c[j[yes]]=5
    return c,hit

def probes(clock,f,prm,q,notice,g,vec):
    codes=[]
    for d in vec:
        ball=q.astype(float).copy()
        ball[:,[9,1,2]]+=d*.001
        codes.append(mesh(clock,f,prm,ball,notice,g)[0])
    return np.stack(codes,1)

def swept(clock,st,sign,q):
    n=len(st)
    t=clock.dt
    flat=st.reshape(-1,75)
    a=clock.task.racket(clock.task.kin(flat),torch.full((len(flat),),float(sign)))
    pk=lambda m,s:tuple(x.reshape(n,11,3)[:,s].reshape(-1,3) for x in m)
    query=torch.tensor(q,dtype=torch.float32)
    ball,vin,spin=(query[:,None,k:k+3].expand(-1,10,-1).reshape(-1,3) for k in (0,3,6))
    count=(query[:,9,None]-torch.tensor(v.STAMPS[1:]*t,dtype=torch.float32)).reshape(-1)
    hit,legal,_=v.contacted_return(ball,vin,spin,count,pk(a,slice(None,-1)),pk(a,slice(1,None)),t,table_y=clock.table_y)
    hit=hit.reshape(n,-1)
    return (hit.any(1)&legal.reshape(n,-1)[torch.arange(n),hit.int().argmax(1)]).numpy()

def final_grid(lab,h):
    return grid(h,motion(lab,np.arange(-75,76)*.001,h)[0])

def check(clock,f,prm,q,cmd,notice,lab,h,held):
    n=len(q);sign=1-2*(f%2)
    z=np.zeros((n,17)); stage=np.zeros(n,'i1')
    probe=np.full((n,2,6),-1,'i1')
    outer=np.full((n,2,8),-1,'i1')
    st=frames(lab,v.STAMPS*clock.dt,h)
    w,angle,pos,speed=stats(clock,st[:,:6],cmd,sign)
    raw=clock.adapted(f,prm,v.STRIKE_FRAME+v.STAMPS[:6])
    ow,oa,_,_=stats(clock,raw,cmd,sign)
    # Arm and waist limits throughout approach/recovery. Direct velocity limits
    # at contact are imposed during fitting. Test the full clamped trajectory.
    phase=np.arange(-100,62)*.01
    p,dq=motion(lab,phase,h)
    vmax=dq.abs().amax((1,2)).numpy()
    shape=(p[:,1:]-p[:,:-1]).abs().amax((1,2)).numpy()
    good=np.isfinite(vmax)&(vmax<=16)&(shape<=.16+1e-5)&(lab[:,20]>=.16)
    good &= (np.linalg.norm(speed[:,-1]-cmd,axis=1)<=.32)
    good &= (np.linalg.norm(pos[:,-1]-q[:,:3],axis=1)<=.048)&(angle[:,-1]<=10.)
    stage[good]=1
    good &= swept(clock,st,sign,q)
    stage[good]=2
    g=final_grid(lab,h)
    oldcode,old=mesh(clock,f,prm,q,notice,clock.mesh_grids[f])
    code,hit=mesh(clock,f,z,q,notice,g)
    good &= (code==5)&(oldcode==5)
    stage[good]=3
    target=cmd/np.linalg.norm(cmd,axis=1,keepdims=True)
    def errors(a):
        ang=np.degrees(np.arccos((a[:,10:13]*target).sum(1).clip(-1,1)))
        dv=np.linalg.norm(a[:,7:10]-cmd,axis=1)
        return ang,dv
    a0,s0=errors(old);a1,s1=errors(hit)
    # Similarity to the original professor trajectory is useful only after
    # guarding the accuracy of the first contact and the last 100 ms.
    good &= (a1<=a0+1.)&(s1<=s0+.08)&(angle[:,0]<=oa[:,0]+5.)
    stage[good]=4
    j=np.flatnonzero(good)
    if len(j):
        good[j]=clock.native.clear(grid(h,p[j]),z[j]).astype(bool)
    stage[good]=5
    j=np.flatnonzero(good)
    if len(j):
        probe[j,0]=probes(clock,f,prm[j],q[j],notice[j],clock.mesh_grids[f],INNER)
        probe[j,1]=probes(clock,f,z[j],q[j],notice[j],g[j],INNER)
        good[j]=acceptable(probe[j,0],probe[j,1])
    stage[good]=6
    j=np.flatnonzero(good&held)
    if len(j):
        outer[j,0]=probes(clock,f,prm[j],q[j],notice[j],clock.mesh_grids[f],OUTER)
        outer[j,1]=probes(clock,f,z[j],q[j],notice[j],g[j],OUTER)
    return dict(stage=stage,probes=probe,outer=outer,old_code=oldcode,new_code=code,old_angle=a0,new_angle=a1,
                old_dv=s0,new_dv=s1,old_pre=oa[:,0],new_pre=angle[:,0],
                old_wrist=ow[:,-1,2],new_wrist=w[:,-1,2],vmax=vmax)

class Support:
    """Select only where nearby qualified training teachers agree in joint space."""
    def __init__(self,h):
        self.data=[]
        with np.load(FT48,allow_pickle=False) as b:
            train=(np.arange(len(b['family']))*2654435761%2**32)%5!=0
            xyz,vel,delta=b['target_position_offset'],b['target_velocity'],b['strike_q']
            for f in (0,1):
                ix=np.flatnonzero(train&b['qualified']&(b['family']==f))
                self.data.append((cKDTree(self.key(xyz[ix],vel[ix])),h[7+C]+delta[ix][:,C],ix))

    @staticmethod
    def key(x,u):
        return np.column_stack([x/.05,u/.5])

    def match(self,s,x,u,fit):
        tree,pose,ix=self.data[s]
        dist,j=tree.query(self.key(x,u),k=8)
        diff=np.abs(pose[j]-fit[:,None,:10])
        # Require three independently stored neighbours within the command
        # tolerance, close in waist and all seven arm joints. No target lookahead
        # in the controller: this is exclusively offline teacher certification.
        good=(dist<=1.5)&(diff.max(2)<=.25)&(np.linalg.norm(diff,axis=2)<=.45)
        i=np.arange(len(x))
        return good.sum(1),ix[j[i,np.argmax(good,axis=1)]],dist[:,0]

def save(name,sha,root,cache,clock,eng,support,h):
    if file_sha(ASSETS/name)!=sha:raise ValueError(name)
    with np.load(ASSETS/name) as data,np.load(cache/name) as fits:
        take='row pos cmd incoming contact_offset notice center codes'.split()
        d={k:data[k] for k in take}
        ids=d['row'];fams=d['codes'][:,0];n=len(ids)
        if not np.array_equal(fits['row'],ids) or str(fits['source_sha256'])!=sha:raise ValueError(name)
        params=np.empty((n,6,17),'f4');params.fill(np.nan)
        params[data['available']]=data['params']
        origin=params[np.arange(n),fams]
        fit=fits['fit']
        idx=np.cumsum(np.unpackbits(data['change'],axis=-1,count=61).ravel(),dtype='i4').reshape(n,3,61)-1
        lock=((data['events'][:,10][idx]>0)*np.arange(61)).max(2)
    held=(ids*2654435761%2**32)%5==0
    duration=lock.min(1).astype('f4')*.02
    home=d['center']
    xyz,cmd=d['pos'],d['cmd']
    allq=np.column_stack((xyz,d['incoming'],d['contact_offset']))
    accepted=np.full(n,-1,'i1')
    stage=np.full((n,2),-1,'i1');support_count=np.zeros((n,2),'i1')
    source=np.full((n,2),-1,'i8')
    chosen=np.zeros((n,22),'f4')
    metrics={}
    for side in (0,1):
        ix=np.flatnonzero((fams%2==side)&(duration>=.16-1.e-6)&(duration<=1.))
        if len(ix)==0:continue
        for alt in (0,1):
            sc,src,_=support.match(side,xyz[ix],cmd[ix],fit[ix,alt])
            support_count[ix,alt]=sc;source[ix,alt]=np.where(sc>=3,src,-1)
    for y,solver in eng.items():
        clock.native=solver;clock.table_y=y
        for f in range(6):
            for alt in (0,1):
                # Unmodified direct goal first. The shifted candidate accounts
                # for ball radius and the side-dependent site-to-surface offset.
                use=np.flatnonzero((fams==f)&(home==np.float32(y))&(accepted<0)&(support_count[:,alt]>=3)
                  &(fit[:,alt,20]<=.03)&(fit[:,alt,21]>=np.cos(np.radians(10)))&(fit[:,alt,22]<=.32))
                for start in range(0,len(use),384):
                    j=use[start:start+384]
                    lab=labels(fit[j,alt],duration[j],h)
                    res=check(clock,f,origin[j],allq[j],cmd[j],d['notice'][j],lab,h,held[j])
                    stage[j,alt]=res['stage']
                    good=res['stage']==6
                    accepted[j[good]]=alt
                    chosen[j[good]]=lab[good]
                    for k,val in res.items():
                        if k=='stage':continue
                        if k not in metrics:
                            metrics[k]=np.full((n,)+val.shape[1:],-1 if val.dtype.kind=='i' else np.nan,dtype=val.dtype)
                        metrics[k][j]=val
    path=root/name
    if path.exists():raise FileExistsError(path)
    v.atomic_npz(path,row=ids,stage=stage,source=source,support=support_count,label=chosen,accepted=accepted,
                 family=fams,held=held,lock=lock,source_sha256=sha,**metrics)
    print(name,'supported',int((support_count.max(1)>=3).sum()),'stages',np.bincount(stage.max(1)+1,minlength=8),
          'kept',int((accepted>=0).sum()),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('build','cache','root'):p.add_argument(key,type=Path)
    p.add_argument('--threads',type=int,default=6);p.add_argument('--start',type=int,default=0);p.add_argument('--step',type=int,default=1)
    args=p.parse_args()
    args.root.mkdir(parents=True,exist_ok=True)
    clock,_,eng=engines(args.build,args.threads)
    h=Direct().hold;support=Support(h)
    for name,sha in list(json.loads((ASSETS/'v12_bank.json').read_text())['files'].items())[args.start::args.step]:
        save(name,sha,args.root,args.cache,clock,eng,support,h)
