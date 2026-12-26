# 末端位置、法向和速度求解

先读 precise，再查 lsbox 的有界最小二乘和 approach 的轨迹连接。这里是站立候选路径，不能以准备站姿替代迈步末端的骨盆。

这里保留实验脚本的原函数供阅读。代码依赖当时的批处理环境，截取后不能直接执行。文件指纹和起止行见 [来源记录](../evidence/ik_sources.json)。

## precise.py · precise

```python
def precise(ix,mode=0,shift=0.,tilt=0.,blend=0.,pre=.0,adaptive=None):
 orig=ref[seed[ix],60].astype(float)
 st=np.tile(ready.astype(float),(len(ix),1))
 st[:,qcols]=orig[:,qcols]
 pri=st[:,qcols].copy()
 pri[:,1]-=.049
 pri[:,2]-=.04
 pri[:,9]-=np.sign(pri[:,9])*.24
 orig_fk=fk(orig);qu=unit(cmd[ix])
 adj=unit(qu+np.array([0.,0.,tilt]))
 c,n,v=ideal(ix);toward=orig_fk[:,12:15]-orig_fk[:,:3]
 toward=unit(toward-(toward*qu).sum(1)[:,None]*qu)
 c=c+.007*toward-.003*qu
 # Keep the original off-centre target if it has already passed collision checks.
 if mode==1:
  c=np.where(known[ix,None],orig_fk[:,:3],c)
 if mode==2:
  pri[:,1]-=.084;pri[:,4]-=.18;pri[:,6]+=.16;pri[:,9]*=.58
 if mode==3:
  c+=.004*toward
 c+=shift*cmd[ix]
 if adaptive is not None:
  bias,shiftpos,speed,post=adaptive
  adj=unit(qu+bias); c+=shiftpos;v+=speed;pri+=post
 lower=lo[act]+np.array([.025,.060,.064,.025,.045,.025,.025,.04,.045,.05])
 upper=hi[act]-np.array([.025,.060,.054,.025,.045,.025,.025,.04,.045,.05])
 if mode==2:upper[1:3]-=.055
 st[:,qcols]=pri.clip(lower,upper)
 for k in range(10):
  z=fk(st);cur=-side[ix,None]*z[:,3:6]
  J=jac(st)
  V=J[:,3:];J[:,3:]=.23*(V-cur[:,:,None]*(V*cur[:,:,None]).sum(1)[:,None,:])
  target=np.c_[c-z[:,:3],.23*np.cross(cur,adj)]
  val=st[:,qcols]
  w=(.015 if k<5 else .006)
  dx=lsbox(J,target,pri-val,weights*w*w,(lower-val,upper-val))
  st[:,qcols]+=dx.clip(-.22,.22)
 # Angular-rate regularized solve with constraints in both directions.
 J=jac(st);J[:,3:]*=.092
 val=st[:,qcols]
 lim=np.array([2.,1.3,1.45,8.,8.,8.,7.5,6.,4.5,4.5])
 lower=np.maximum(-lim,(lo[act]+.014-val)/.045);upper=np.minimum(lim,(hi[act]-.014-val)/.045)
 vgoal=v.copy()
 st[:,vcols]=lsbox(J,np.c_[vgoal,np.zeros_like(v)],np.zeros((len(ix),10)),weights*.000145,(lower,upper))
 return approach(ix,st,'stand',style=1,blend=blend)
```

## precise.py · lsbox

```python
def lsbox(J,r,prior,reg,bounds,N=7):
 # Iterative active set. Saturated DoFs are frozen after solving a local step.
 H=J.transpose(0,2,1)@J+np.diag(reg)
 g=matmul(J.transpose(0,2,1),r)+prior*reg
 x=np.zeros_like(g);ii=np.arange(len(g))
 low,high=bounds
 for _ in range(N):
  if not len(ii):break
  x[ii]=np.linalg.solve(H[ii],g[ii,:,None])[:,:,0]
  viol=np.maximum(low[ii]-x[ii],x[ii]-high[ii])
  active=viol.max(1)>1.e-8
  jj=viol[active].argmax(1);ii=ii[active]
  q=x[ii,jj].clip(low[ii,jj],high[ii,jj])
  g[ii]-=H[ii,:,jj]*q[:,None]
  H[ii,:,jj]=0.;H[ii,jj,:]=0.;H[ii,jj,jj]=1.;g[ii,jj]=q
 return x.clip(low,high)
```

## solve.py · ideal

```python
def ideal(ix,dr=0,tilt=None):
 n=unit(cmd[ix]);v=cmd[ix].copy()
 if tilt is not None:
  n=unit(n+tilt)
 c=tar[ix]-(.0202+.013208*(side[ix,None]<0)+dr)*n-d['offset'][ix,None]*v
 return c,n,v
```

## solve.py · poly

```python
def poly(a,b,va,vb,s,T,kind=0):
 # C2 interpolation with specified final velocity, or a smoother cubic preparation
 t=s;z=1-t
 if kind==1:
  l=t*t*(3-2*t);dl=6*t*z
  u=t*z*z;du=z*(1-3*t);v=-t*t*z;dv=t*(3*t-2)
 else:
  l=t**3*(10-15*t+6*t*t);dl=30*t*t*z*z
  u=t*z**3*(1+3*t);du=1-18*t*t+32*t**3-15*t**4
  v=-z*t**3*(1+3*z);dv=-12*t*t+28*t**3-15*t**4
 return a+(b-a)*l+T*(va*u+vb*v), (b-a)*dl/T+va*du+vb*dv
```

## solve.py · approach

```python
def approach(ix,st,anchor='base',late=0,style=0,speedup=1.0,blend=.0):
 # Prior packets are preserved bit-for-bit. New joint references start at the stroke lock.
 n=len(ix);o=ref[ix].copy()
 start=60-ticks[ix];prev=o[np.arange(n),start-1].astype('d')
 t=np.arange(140)[None,:,None]
 orig=o.copy()
 active=t>=start[:,None,None]
 if anchor=='stand':
  # Blend all joints that are outside the solving block back into the standard-ready stance.
  nrm=np.clip((t-start[:,None,None]+1)/5.,0,1)
  u=(nrm**3)*(10-15*nrm+6*nrm*nrm)
  o=np.where(active,(1.-u)*prev[:,None,:]+u*ready[None,None,:],o).astype('f')
  o[:,:,3:7]=unit(o[:,:,3:7])
 elif (~known[ix]).any():
  no=~known[ix];o[no]=np.where(active[no],ready,orig[no])
 end=60.+late/20.
 delta=1.
 phase=(t-start[:,None,None]+delta)/np.maximum(3.,end-start[:,None,None]+delta)
 q0=prev[:,None,qcols];v0=prev[:,None,vcols].clip(-3,3);q1=st[:,None,qcols];v1=st[:,None,vcols]
 dur=(end-start[:,None,None]+delta)*.02
 q,v=poly(q0,q1,v0,v1,phase.clip(0,1),dur,style)
 if blend>0:
  # Redistribute velocity towards the final swing without editing the original action family.
  old=ref[ix][:,60,:];loff=(1-phase.clip(0,1))**2*phase.clip(0,1)**2*16
  q2=orig[:,:,qcols];v2=orig[:,:,vcols]
  v=v+(v2-v)*loff*blend+(q2-q)*(32*phase*(1-phase)*(1-2*phase)/dur)*blend*(phase<1)
  q=q+(q2-q)*loff*blend
 # Controlled brake to neutral. First preserve racket velocity around contact, then damp it.
 brake=.13/speedup;after=(t-end)*.02
 q2=q1+v1*brake/2.
 q2=np.clip(q2,lo[act]+.01,hi[act]-.01)
 z1,z2=poly(q1,q2,v1,0.,(after/brake).clip(0,1),brake,0)
 settle=.70/speedup
 retq,retv=poly(q2,ready[None,None,qcols],0.,0.,((after-brake)/settle).clip(0,1),settle,0)
 dq=np.where(after<=brake,z1,retq);dv=np.where(after<=brake,z2,retv)
 q=np.where(after<=0,q,dq);v=np.where(after<=0,v,dv)
 q2=q.clip(lo[act]+.004,hi[act]-.004)
 v=np.where(abs(q-q2)>1.e-6,0.,v)
 o[:,:,qcols]=np.where(active,q2,orig[:,:,qcols])
 o[:,:,vcols]=np.where(active,v,orig[:,:,vcols])
 o[t[:,:,0]<start[:,None]]=orig[t[:,:,0]<start[:,None]]
 return o
```
