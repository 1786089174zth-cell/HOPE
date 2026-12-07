"""Record the frozen evaluation policy. Extend only the filmed follow-through, and verify official outcomes."""
import argparse,csv,inspect,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
p=argparse.ArgumentParser()
for k in ('pkg','ckpt','dest'):p.add_argument(k,type=Path)
p.add_argument('--extend',action='store_true')
args=p.parse_args()
sys.path[:0]=[str(args.pkg),str(args.pkg/'tools/real')]
import paired_stream as ps
import check_window_landing as phys
score0=ps.score
paddle0,fly0=phys.paddle_contact,phys.fly
frame0=ps.FourStrokeTask.frame
n_calls=0
this=[]
batches=[]
keys=('point','vin','spin','normal','surface','vout','wout','cmd')
def frame(self,state,prev,tape,noise=True):
    if n_calls%4==0:
        pose=torch.cat((state[:,:7],state[:,13:44]),1)
        this.append((pose.detach().cpu().numpy().copy(),tape['obs_tvel'].detach().cpu().numpy().copy()))
    return frame0(self,state,prev,tape,noise=noise)
def score(t,states,family,center,vin,spin,shifts,net,**kw):
    global n_calls
    if n_calls%4:
        n_calls+=1
        return score0(t,states,family,center,vin,spin,shifts,net,**kw)
    cache={}
    def hit(v,s,n,w,**opts):
        cache.update(vin=v,spin=w,normal=n,surface=s)
        return paddle0(v,s,n,w,**opts)
    def flight(point,vo,wo,net_x,table_y):
        cache.update(point=point,vout=vo,wout=wo)
        xy,good=fly0(point,vo,wo,net_x,table_y)
        cache.update(xy=xy)
        return xy,good
    phys.paddle_contact,phys.fly=hit,flight
    try:result=score0(t,states,family,center,vin,spin,shifts,net,**kw)
    finally:phys.paddle_contact,phys.fly=paddle0,fly0
    out=kw['mesh_result']
    labels=out['touch'][:,0]
    ix=np.flatnonzero(labels)
    event_t=out['touch_time'][ix,0]
    full_clock=(np.arange(len(this))-ps.STRIKE_FRAME)*.02
    frames=np.searchsorted(full_clock,event_t+1e-10,side='right')-1
    cache['cmd']=np.stack([f[1] for f in this])[frames,ix]
    result_batch=dict(pose=np.stack([f[0] for f in this],axis=1),t_hit=out['touch_time'][:,0],contact=labels,legal=out['legal'][:,0],
                      center=center, incoming=vin, incoming_spin=spin,arrival=kw['arrival_offset'])
    for k in (*keys,'xy'):
        values=np.asarray(cache[k])
        block=np.full((len(center),values.shape[1]),np.nan)
        block[ix]=values
        result_batch[k]=block
    batches.append(result_batch)
    this.clear()
    n_calls+=1
    return result
ps.FourStrokeTask.frame=frame
ps.score=score
src=inspect.getsource(ps.run)
a='for tick in range(STRIKE_FRAME + 6):'
b='if tick >= STRIKE_FRAME - 5:'
assert src.count(a)==src.count(b)==1
if args.extend: src=src.replace(a,'for tick in range(STRIKE_FRAME + (36 if mode == "delayed" else 6)):').replace(b,'if STRIKE_FRAME - 5 <= tick <= STRIKE_FRAME + 5:')
exec(compile(src,'paired_stream_extended','exec'),ps.__dict__)
diag=args.dest/('heldout_trace_extended.csv' if args.extend else 'heldout_trace_check.csv')
ps.run(SimpleNamespace(checkpoint=args.ckpt,out=diag,worlds=96,seed=37,limit=192,reference_actor=False))
def read(name):
    with name.open() as f:return list(csv.DictReader(f))
baseline=[r for r in read(args.dest/'heldout_modes.csv') if r['mode']=='delayed']
check=[r for r in read(diag) if r['mode']=='delayed']
assert len(check)==len(baseline)==192
for a,b in zip(baseline,check):
    assert a['row']==b['row'] and a['family']==b['family'] and a['first_lead_s']==b['first_lead_s']
data={k:np.concatenate([e[k] for e in batches]) for k in batches[0]}
np.testing.assert_array_equal(data['legal'],[int(e['legal_return']) for e in check])
np.savez_compressed(args.dest/('heldout_extended.npz' if args.extend else 'heldout_motion.npz'),row=np.array([int(e['row']) for e in check]),**data)
print('Identical scored outcomes',sum(all(x[k]==y[k] for k in ('mesh_contact','legal_return')) for x,y in zip(check,baseline)), 'of 192. Extended',args.extend,flush=True)
