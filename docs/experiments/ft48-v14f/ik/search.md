# 初值与可达性搜索

同动作多初值的早期批处理实现。这里的排序用于压缩候选集，最终是否使用教师要以正式入口的索引和证书为准。

这里保留实验脚本的原函数供阅读。代码依赖当时的批处理环境，截取后不能直接执行。文件指纹和起止行见 [来源记录](../evidence/ik_sources.json)。

## reach.py · initial

```python
def initial(s):
 s.d2['zone']=s.code.astype(int)
 s.near=trees(s.d,s.b)
 s.normal=swap(s)
 m=v.mujoco.MjModel.from_xml_path(str(v.a3.GATE3_XML));h,mid=v.blade_outline(m)
 s.sol=reachkin.Batch(str(v.a3.GATE3_XML),list(v.a3.JOINTS),list(g.C),h,mid,int(os.environ['WORKERS']),0.)
```

## reach.py · solve

```python
def solve(s,j,n,seed,kmax):
 f=int(s.code[j[0]])-1;assert (s.code[j]==f+1).all() and f<6
 prior=s.near(j,f,16)
 pose,box,track=clock(f);d=s.d
 i=np.repeat(j,n);r=np.arange(len(i));b=r//n;z=r%n
 rng=np.random.default_rng([seed,int(j[0]),n,f])
 raw=d['q'][i].astype(float);q=raw[:,:3];vel=raw[:,3:6];cmd=d['cmd'][i].astype(float)
 normal=cmd/np.linalg.norm(cmd,axis=1,keepdims=True)
 p0=prior[b,rng.integers(0,16,len(i))].astype(float)
 p0[z==0]=prior[:,0]
 use=(z%6==2)&s.u['same'][i]&(s.u['source'][i]>=2)&np.isfinite(s.b['params'][i,:10]).all(1)
 p0[use]=s.b['params'][i[use],:10]
 prev=s.st['prev'][i][:,13+phy.C].astype(float);span=(s.u['ticks'][i]+1.)*.02
 p0+=rng.normal(size=p0.shape)*[.08,.09,.1,.25,.32,.38,.31,.39,.12,.16]*rng.choice([.0,.15,.43,1.,1.36],len(i))[:,None]
 # Nominal timing correction uses the registered teacher reference only. The runtime does not observe q.
 t=raw[:,9]*(vel*normal).sum(1)/np.minimum(-.25,((vel-cmd)*normal).sum(1))
 dr=(vel-cmd)*t[:,None]-vel*raw[:,9,None]
 dr*=np.minimum(1,.020/(np.linalg.norm(dr,axis=1,keepdims=True)+1.e-8))
 hand=rng.normal(size=(len(i),3));hand[:,1]+=1.0 if f%2==0 else -.4
 angle=rng.uniform(-np.pi,np.pi,len(i));rho=rng.uniform(0,.012,len(i))
 aim=np.c_[np.zeros(len(i)),np.cos(angle),np.sin(angle)]*rho[:,None];aim-=normal*(aim*normal).sum(1,keepdims=True)
 aim[z%8==0]=0;aim+=dr*rng.choice([.25,.75,1.,1.],len(i))[:,None]
 grip=rng.uniform(-.003,.017,len(i));grip[z%8==0]=.004
 visible=np.c_[prev,span,rng.choice([2.95,3.4,3.85,4.5,5.2],len(i)),grip,rng.uniform(.18,.98,len(i))]
 p=np.empty((len(i),17),'f4');m=np.empty((len(i),8),'f4')
 for k in range(8):
  x=r[k::8];dep=[-.003,.000,-.007,.002,-.009,-.002,-.006,-.003][k]
  if not len(x):continue
  sol=s.sol.solve(pose,q[x]+aim[x],cmd[x],p0[x],box,int(1-2*(f%2)),dep,0.,hand[x],[.0,.06,.19,.02,.21][k%5],
      [.00014,.00098,.0025,.009,.00066][k%5],[.25,.32,.71,.12,.27,.16][k%6],int(k%2),track,[.1,.46,.8,.2,.95][k%5],[1.19,1.266,1.15,1.28][k%4],
      [22.,14.,33.,18.,13.][k%5],[4.8,2.8,3.5,4.2,6.,3.1][k%6],[.00015,.00038,.00072,.0011,.00028][k%5],visible[x])
  p[x]=sol[:,:17];m[x]=np.c_[sol[:,17:20],np.linalg.norm(sol[:,25:28]+aim[x],axis=1),sol[:,23],g.limits(None,f,p[x])]
 p=p.reshape(len(j),n,17);m=m.reshape(len(j),n,8);ok=valid(p,m)
 a=dict(j=j,p=p,m=m,ok=ok)
 ct=rankpool(s.d2,s.lab.sw,a)['quick'].astype(float)
 speed=(phy.base[f,60,13+phy.C[-2:]]+p[:,:,8:10]-s.st['prev'][j][:,None,13+phy.C[-2:]])/((s.u['ticks'][j,None,None]+1.)*.02)
 delta=np.max(abs(speed),2)
 cost=(21.-ct[:,:,0])*3+(36.-ct[:,:,1])+ct[:,:,2]*.17+.035*m[:,:,4]+.008*m[:,:,6]+.003*m[:,:,7]+.42*m[:,:,2]+.058*delta+2.*np.maximum(delta-3.3,0)
 cost[~ok]=np.inf
 order=np.argsort(cost,axis=1)[:,:kmax];idx=np.arange(len(j))[:,None],order
 return dict(j=j,p=p[idx],ok=ok[idx],rank=cost[idx],valid=ok.sum(1),trial=np.full(len(j),n,int))
```
