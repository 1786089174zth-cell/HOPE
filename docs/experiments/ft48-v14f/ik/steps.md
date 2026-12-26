# 左右迈步和双腿支撑

左跨示例固定骨盆与上肢，改两腿。右迈示例保留原动作骨盆和双腿，在计划击球帧重新适配腰臂。

这里保留实验脚本的原函数供阅读。代码依赖当时的批处理环境，截取后不能直接执行。文件指纹和起止行见 [来源记录](../evidence/ik_sources.json)。

## stance.py · Support

```python
class Support:
 def __init__(self,s):
  self.s=s;self.m=m=s.arm.m;self.d=mujoco.MjData(m);self.qi=s.arm.qi;self.di=s.arm.di
  self.ids=[m.body(k+'_ankle_roll_Link').id for k in ['left','right']]
  self.ranges=np.array([m.jnt_range[m.actuator_trnid[i,0]]for i in leg])
  self.bank={};self.calls=0
 def fk(self,x):
  d=self.d;d.qpos[:7]=x[:7];d.qpos[self.qi]=x[13:44]
  mujoco.mj_kinematics(self.m,d)
  return d.xpos[self.ids].copy(),d.xmat[self.ids].reshape(2,3,3).copy()
 def solve(self,x,idx):
  m,d=self.m,self.d;start=x[idx];contact=x[60];a,U=self.fk(start);b,V=self.fk(contact)
  degrees=Rotation.from_matrix(V@U.transpose(0,2,1)).as_rotvec()
  mat=np.zeros((6,m.nv));target=x.copy()
  # Public commitment, smooth lift and land by -100 ms. The other foot stays planted.
  if idx>=54:return None
  for k in range(idx+1,60):
   u=min((k-idx)/(55-idx),1.);w=u*u*u*(10-15*u+6*u*u)
   xyz=a+w*(b-a);xyz[0,2]+=.022*64*u**3*(1.-u)**3
   R=Rotation.from_rotvec(w*degrees).as_matrix()@U
   r=target[k]
   for it in range(15):
    val,rot=self.fk(r);error=np.column_stack([xyz-val,Rotation.from_matrix(R@rot.transpose(0,2,1)).as_rotvec()])
    if np.max(np.abs(error))<1.e-6:break
    mujoco.mj_comPos(m,d)
    for side in range(2):
     ix=leg[6*side:6*(side+1)];mujoco.mj_jacBody(m,d,mat[:3],mat[3:],self.ids[side]);J=mat[:,self.di[ix]]
     step=J.T@np.linalg.solve(J@J.T+1.e-7*np.eye(6),error[side])
     r[13+ix]+=np.clip(step,-.20,.20)
   else:return None
  sample=target[idx:61,13+leg].astype('d');v0=start[44+leg].astype(float);v1=contact[44+leg].astype(float)
  t=np.arange(len(sample))*.02;cs=CubicSpline(t,sample,axis=0,bc_type=((1,v0),(1,v1)))
  target[idx+1:60,44+leg]=cs(t[1:-1],1)
  fine=np.arange((len(t)-1)*4+1)*.005
  pos=cs(fine);dq=cs(fine,1)
  margins=np.minimum(pos-self.ranges[None,:,0],self.ranges[None,:,1]-pos)
  vpeak=np.max(abs(dq));gap=np.max(abs(sample[1]-sample[0]));lim=margins.min()*57.29578
  peak=np.max(np.abs(np.diff(sample,axis=0)))
  if lim<1 or vpeak>16 or gap>.16 or peak>.32:return None
  # Check actual 5 ms interpolated foot poses during the approach and just after landing.
  pad=np.arange(55,61);poses=np.stack([self.fk(target[k])[0]for k in pad]);err=np.max(np.linalg.norm(poses-b,axis=2))*1000
  if err>.1:return None
  return target[idx:61][:,np.r_[13+leg,44+leg]],np.array([vpeak,gap,lim,peak,err])
 def change(self,j,t):
  v=t.copy();info=np.full((len(j),5),np.nan)
  keycols=np.r_[0:13,13+leg,44+leg];cols=np.r_[13+leg,44+leg]
  for n,i in enumerate(j):
   idx=59-int(self.s.u['ticks'][i]);p=t[n,idx:61][:,keycols]
   key=hashlib.sha256(p.tobytes()).digest()
   if key not in self.bank:self.bank[key]=self.solve(t[n],idx)
   if self.bank[key] is None:continue
   data,stat=self.bank[key];info[n]=stat;v[n,idx:61][:,cols]=data
  keep=np.setdiff1d(np.arange(75),cols)
  assert np.array_equal(t[:,:,keep],v[:,:,keep])
  return v,info
```

## right.py · Bench

```python
class Bench:
 def __init__(self,workers=24):
  self.ik=Direct()
  self.clip=R.source_clip()
  self.rest=torch.zeros(75);self.rest[:7]=torch.tensor(self.ik.hold[:7]);self.rest[13:44]=torch.tensor(self.ik.hold[7:])
  self.stance=np.r_[self.clip[60,:7],self.clip[60,13:44]].astype('d')
  self.lo=torch.tensor(v.a3.QDES_LO,dtype=torch.float32)
  self.hi=torch.tensor(v.a3.QDES_HI,dtype=torch.float32)
  self.sw=Sweep();self.dt=.02
  native=vb.compile_native(Path('build').resolve());m=vb.mujoco.MjModel.from_xml_path(str(v.a3.GATE3_XML));poly,mid=v.blade_outline(m)
  self.eng={c:native.Batch(str(v.a3.GATE3_XML),list(v.a3.JOINTS),list(C),poly,mid,workers,c)for c in [-.34,0.]}
  self.native=self.eng[0.]
  t=SimpleNamespace(kin=Kinematics(m,v.a3.JOINTS))
  t.wrist=t.kin.names.index('right_wrist_yaw_Link');t.racket_offset=torch.as_tensor(m.site(v.a3.RACKET_SITE).pos,dtype=torch.float32)
  t.racket=lambda a,s:FourStrokeTask.racket(t,a,s)
  self.task=t
 def motion(self,lab,seconds):
  return R.motion(self.clip,self.rest,C,self.lo,self.hi,torch.tensor(lab,dtype=torch.float32)[:,None],-torch.tensor(seconds,dtype=torch.float32)[None,:])
 def grid(self,lab):
  h=self.motion(lab,np.arange(-75,76)*.001).numpy()
  g=np.zeros((len(h),151,40),'d');g[:,:,:7]=h[:,:,:7];g[:,:,7:38]=h[:,:,13:44]
  return g
 def collision(self,lab,noise,q,home,notice):
  o=np.full(noise.shape[:2],-1,'i1')
  for cy in (-.34,0.):
   ix=np.flatnonzero(home==np.float32(cy))
   if not len(ix):continue
   g=self.grid(lab[ix])
   o[ix]=self.sw.eng[cy].many(g,np.zeros((len(ix),17)),q[ix],noise[ix],notice[ix],1,cy)
  assert (o>=0).all()
  return o
 def label(self,pars,t):
  return labels(pars,t,self.ik.hold)
 def score(self,lab,q,cmd):
  tr=self.motion(lab,np.array([-.10,0.]))
  w,deg,pos,speed=stats(self,tr,cmd,1)
  return np.c_[deg,np.linalg.norm(pos[:,1]-q[:,:3],axis=1)*1000,np.linalg.norm(speed[:,1]-cmd,axis=1),w[:,0,2]*100]
```

## right.py · work

```python
def work():
 d=table();b=Bench();seed,ok,orig=sources(b,d)
 t=np.minimum(d['lock'],d['notice']).astype('f4')
 # No train or test targets are used to select between steps and other motion families.
 pt=d['q'][:,:3];cmd=d['cmd'];unit=cmd/np.linalg.norm(cmd,axis=1,keepdims=True)
 out=[]
 for k,initial,shift in [('source',None,0.),('prof',b.ik.seed[0],0.),('step',seed,0.),('center',seed,.0204)]:
  start=time.time()
  a=orig if initial is None else b.native.direct_ik(b.stance,pt-shift*unit,cmd,initial,b.ik.bounds,1)[:,:20]
  lab=b.label(a,t)
  scores=[]
  for j in range(0,len(t),4096):
   ss=slice(j,j+4096)
   scores.append(b.score(lab[ss],d['q'][ss],cmd[ss]))
  m=np.concatenate(scores);assert np.isfinite(m).all()
  good=(m[:,1]<=5)&(m[:,2]<=48.01)&(m[:,3]<=.2)
  if k=='source':good &=ok
  ids=np.where(ok if k=='source'else -d['commit'][:,1]>=.68)[0]
  print(k,'good',good[ids].sum(),len(ids),'metrics',np.percentile(m[ids], [50,95],axis=0).round(3),'elapsed',time.time()-start)
  np.savez('work/fit-'+k+'.npz',lab=lab,m=m,good=good,source=ok)
```
