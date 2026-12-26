# 逐球动态修正与复测

adapt 使用同球两档跟踪结果生成候选，动态复测还要检查其他延迟。这里的初版站立筛选与最终补充批阈值不同。

这里保留实验脚本的原函数供阅读。代码依赖当时的批处理环境，截取后不能直接执行。文件指纹和起止行见 [来源记录](../evidence/ik_sources.json)。

## adaptive.py · adapt

```python
def adapt(ix,k):
 a=preA['hit'][ix];b=preB['hit'][ix]
 n=unit(cmd[ix]);v=cmd[ix]
 # Two lags are independent calibration runs per question. Nothing is copied from a different shot.
 avg=.47*a+.53*b
 error=n-avg[:,13:16]
 error-=(error*n).sum(1)[:,None]*n
 adjust=clipmag(error*.58,.060)
 speed=clipmag((v-avg[:,16:19])*.36,.075)
 hitoffset=avg[:,7:10]-avg[:,10:13]
 hitoffset-=(hitoffset*n).sum(1)[:,None]*n
 trans=clipmag(hitoffset*.35,.009)
 post=np.zeros((len(ix),10))
 q0=ref[seed[ix],60][:,qcols]
 post[:,1]=-.053;post[:,2]=-.062
 if k=='K':
  return precise(ix,0,.004,adaptive=(adjust,trans*.25,speed,post))
 if k=='M':
  post[:,6]=.32;post[:,3]=-.24;post[:,4]=-.16
  post[:,9]=-.4*q0[:,9]
  return precise(ix,3,.006,adaptive=(adjust*.8,trans*.25,speed*.55,post))
 if k=='N':
  post[:,6]=-.35;post[:,3]=.22;post[:,4]=-.28
  post[:,9]=-.12*q0[:,9];post[:,5]=.33
  return precise(ix,0,.004,adaptive=(adjust*.72,trans*.4,speed*.72,post))
 if k=='J':
  post[:,3]=-.47;post[:,5]=-.45;post[:,6]=.66
  post[:,8]=-.24;post[:,4]=-.38;post[:,2]=-.13
  return precise(ix,0,.002,adaptive=(adjust*.9,trans*.3,speed*.5,post))
 if k in ('U','V'):
  post[:,2]=-.219 if k=='U' else -.117
  post[:,6]=.09
  post[:,0]=-.15 if k=='U' else -.035
  post[:,1]=-.069;post[:,5]=-.13
  post[:,9]=-.24*q0[:,9]
  return precise(ix,0,.008 if k=='U' else .005,adaptive=(clipmag(.67*error,.059),trans*.22,speed*.73,post))
 if k=='T':
  # cap at ~2 degrees for the more conservative option
  post[:,1]=-.085;post[:,2]=-.15;post[:,0]=-.06
  return precise(ix,0,.004,adaptive=(clipmag(error*.28,.0348),trans*.3,speed*.25,post))
 raise ValueError(k)
```

## bench.py · jitter

```python
def jitter(ix,draws,seed):
 # Counter-based, independent per row and deterministic across batches/candidates.
 t=raw[ix].astype(np.uint64)[:,None]*np.uint64(92821)+np.arange(draws*3,dtype=np.uint64)[None,:]+np.uint64(seed)*np.uint64(213185491)
 t=((t^(t>>30))*np.uint64(0xbf58476d1ce4e5b9));t=((t^(t>>27))*np.uint64(0x94d049bb133111eb))
 z=((t^(t>>31))>>11).astype(float)/(2**53)
 angle=z[:,0::3]*2*np.pi;radius=.05*np.sqrt(z[:,1::3])
 return np.stack([.030*z[:,2::3]-.015,radius*np.cos(angle),radius*np.sin(angle)],2)
```

## bench.py · impact

```python
def impact(ix,h,draws,seed):
 path=grid(h,30)
 exact=mesh(path,balls[ix])
 noise=mesh(path,balls[ix],jitter(ix,draws,seed)) if draws else None
 m0=exact[:,0]==5
 out=dict(event=exact[:,0].astype(int),stamp=exact[:,1],hit=exact,normal=angle(exact[:,13:16],cmd[ix]),speed=norm(exact[:,16:19]-cmd[ix]),land=exact[:,32:34],impact_q=h[:,30])
 if draws:
  out['hits']=(noise[:,:,0]==5).sum(1);out['hand']=(noise[:,:,0]==4).sum(1)
 return out
```

## measure.py · direct

```python
def direct(ix,tr,draws,seed):
 start=time.time();pieces=[]
 for k,x in enumerate(slices(ix,192)):
  t=keys(x,tr);h=grid(t,60,.02);y=mesh(h,balls[x]);p=mesh(h,balls[x],jitter(x,draws,seed))
  b=guard(t,60-ticks[x])
  aim=fk(t[:,60])
  pieces.append(dict(hit=y,event=y[:,0].astype(int),hits=(p[:,:,0]==5).sum(1),hand=(p[:,:,0]==4).sum(1),guard=b,
      angle=angle(-side[x,None]*aim[:,3:6],cmd[x]),speed=norm(aim[:,6:9]-cmd[x]),site=norm(aim[:,:3]-tar[x])))
 r=concat(pieces)
 print('ref',len(ix),np.bincount(r['event'],minlength=6),'mean hits',r['hits'].mean(),'body/table',sum(r['guard'][:,0]<.002),sum(r['guard'][:,1]<.002),'wall',time.time()-start)
 return dict(index=ix,**r)
```

## dynamic.py · L15–15

```python
lags=[5,20,10,15,0,25]
```

## dynamic.py · make

```python
def make(d,x,kind,donor=None):
 bind(d,x)
 n=len(x);i=np.arange(n)
 if donor is not None:
  assert not bench.known.any()
  # Use the same-motor neighbour only as an initial pose. Preserve the actual incoming row, timing and pre-lock frames.
  temp=x.copy();temp[:,60]=donor
  precise.ref=temp;adaptive.ref=temp
 if kind=='raw':return precise.precise(i,0,.003)
 u=precise.precise(i,0,.003)
 adaptive.preA={'hit':bench.assess(i,u,5,0,627,end=100)['hit']}
 adaptive.preB={'hit':bench.assess(i,u,20,0,627,end=100)['hit']}
 return adaptive.adapt(i,kind)
```

## dynamic.py · track

```python
def track(ix,x,lag,seed):
 # Paired body-state perturbations for 10/15/25 ms. Stable across batch sizes.
 iv=None
 if lag in [10,15,25]:
  u=bench.raw[ix].astype('uint64')[:,None]*np.uint64(32597011)+np.arange(7,dtype='uint64')[None,:]+np.uint64(77+lag)*np.uint64(39017)
  y=(u^(u>>30))*np.uint64(0xbf58476d1ce4e5b9);z=(y^(y>>27))*np.uint64(0x94d049bb133111eb)
  iv=(((z^(z>>31))>>11).astype(float)/2**52-1)*np.array([0,.005,.005,.02,.02,.02,.02])
 b,h=motor.run(x[ix],np.tile(bench.ready,(len(ix),1)),bench.ticks[ix],np.full(len(ix),lag),iv=iv,end=1200,trace=True)
 h[np.arange(325)[None,:]<(84-4*bench.ticks[ix])[:,None]]=bench.ready
 assert np.isfinite(h).all() and np.isfinite(b).all()
 g=bench.guard(h,84-4*bench.ticks[ix])
 r=bench.impact(ix,h[:,54:97],1200,seed)
 ok=rules.secure(dict(b=b,g=g))
 return np.c_[r['event'],r['hits'],r['hand'],r['normal'],r['speed'],ok,b[:,29],b[:,24],b[:,2],b[:,3],b[:,31],g[:,:2].min(1),g[:,2:6].max(1)]
```

## dynamic.py · test

```python
def test(d,x,new):
 bind(d,x)
 assert np.isfinite(new).all()
 n=len(x);i=np.arange(n);known=bench.known
 before=np.arange(140)[None,:]<60-bench.ticks[:,None]
 assert np.array_equal(x[before],new[before])
 vals=np.full((n,7,13),np.nan);original=vals.copy()
 why=np.zeros(n,'i1');angles=np.zeros(n);vel=np.zeros(n)
 # All direct, timed, control and collision checks must hold. Retain originals in the event of a tie.
 curve=extra.curve(i,new)
 why[(curve[:,0]<-1.e-5)|(curve[:,1]>16.00001)]=1
 def direct(j,a):
  with contextlib.redirect_stdout(io.StringIO()):r=measure.direct(j,a,1200,715104)
  return np.c_[r['event'],r['hits'],r['hand'],r['angle'],r['speed'],r['guard'][:,:2].min(1),r['site']]
 q=i[why==0]
 if len(q):
  v=direct(q,new);vals[q,0,:7]=v
  ok=(v[:,0]==5)&(v[:,1]==1200)&(v[:,3]<=5)&(v[:,4]<=.15)&(v[:,5]>=.002)&(v[:,6]<.055)
  why[q[~ok]]=2
 q=i[(why==0)&known]
 if len(q):original[q,0,:7]=direct(q,x)
 for j,lag in enumerate(lags,1):
  q=i[why==0]
  if not len(q):break
  seed=1357700+lag*2591
  newstats=track(q,new,lag,seed);vals[q,j]=newstats
  fail=np.select([newstats[:,5]==0,newstats[:,0]!=5,newstats[:,1]<1176],[1,2,3],default=0)
  why[q[fail>0]]=10*j+fail[fail>0]
  p=i[(why==0)&known]
  if len(p):
   orig=track(p,x,lag,seed);original[p,j]=orig
   good=(vals[p,j,1]>=orig[:,1])&(vals[p,j,2]<=orig[:,2])
   why[p[~good]]=10*j+4
   if j==5:
    av=vals[p,1:j+1,3:5].mean(1);bo=original[p,1:j+1,3:5].mean(1)
    why[p[((av-bo)>[.5,.025]).any(1)]]=55
 p=i[(why==0)&known]
 if len(p):
  gain=((vals[p,1:,1]>original[p,1:,1])|(vals[p,1:,2]<original[p,1:,2])|(original[p,1:,5]==0)|(original[p,1:,0]!=5)).any(1)
  gain|=(vals[p,1:,3].mean(1)+.5<original[p,1:,3].mean(1))|(vals[p,1:,4].mean(1)+.025<original[p,1:,4].mean(1))
  why[p[~gain]]=66
 return dict(**d,why=why,curve=curve,stats=vals.astype('f'),base=original.astype('f'),poses=new[why==0],code=bench.code)
```
