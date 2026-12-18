from pathlib import Path
import json
import math
import subprocess
import sys
import types

import numpy as np
import pytest
import torch
from supermimic_hope.core import ft48_v13 as v
from supermimic_hope.core.ft48_v12 import tracking as old
from tools.supergate.hand_contract import contract

ROOT = Path(__file__).resolve().parents[3]
CPP = ROOT / 'a3_deploy/a3_deploy_example/src/a3/a3_deploy_onnx_ref/include/a3_pingpong'


def test_narrow_band_endpoint_and_cold_launch(tmp_path,monkeypatch):
    meta = dict(causal_hand_bounds='-.58,-.275,.1',ft48_v12_bank='0'*64,
                hitter_pure_pos_support_per_clip='.55,.61,-.92,-.275,.794,1.548;.55,.61,-.275,.661,.793,1.728')
    fake=types.SimpleNamespace(load=lambda *a,**k: types.SimpleNamespace(metadata_props=[
        types.SimpleNamespace(key=i,value=j) for i,j in meta.items()]))
    monkeypatch.setitem(sys.modules,'onnx',fake)
    (tmp_path/'exported').mkdir()
    (tmp_path/'exported/policy.onnx').write_bytes(b'stub')
    (tmp_path/'planner').mkdir()
    path=tmp_path/'planner/mixed_six.json'
    with pytest.raises(ValueError):
        contract(tmp_path)
    p=dict(ft48_v12=True,swing_side_fh_y_range=[-.92,-.275],swing_side_bh_y_range=[-.275,.661],
           swing_side_split_y=-.275,swing_side_hysteresis_y=0.,swing_side_reference_mode="session_home_v1")
    def dump():
        path.write_text(json.dumps(dict(hope_planner=dict(ros__parameters=p))))
    dump()
    r=contract(tmp_path)
    assert r["split"]==-.275 and contract(tmp_path,"historical")["split"]==-.34
    f,b=([float(x) for x in r[k].split(',')] for k in ['fh','bh'])
    for y in [-.92,-.34,-.3247,math.nextafter(-.275,-1),-.275,math.nextafter(-.275,1),.64]:
        assert (f[0]<=y<=f[1]) == (y<=-.275)
        assert (b[0]<=y<=b[1]) == (y>-.275)
    for x in ['-.34','nan']:
        with pytest.raises(ValueError):
            contract(tmp_path,split=x)
    p["swing_side_bh_y_range"][0]=-.34
    dump()
    with pytest.raises(ValueError):
        contract(tmp_path)


def test_lock_time_identity():
    s=np.zeros((v.SIZE,6),dtype='u1')
    s[:,2]=95
    t=np.full((3,6),380,dtype='i4')
    a=torch.zeros(3,2,61,12)
    a[:,:,:25,9]=1
    a[:,:,:25,1:6]=torch.tensor([-.2,1.2,2.,.3,.2])
    a[:,:,:21,8]=-1
    a[:,:,:21,11]=2
    a[:,:,:19,10]=4
    a[:,1,:20,1:6]=torch.tensor([.12,.94,.5,-.1,.2])
    a[:,1,:20,6]=-.15
    before=a.clone()
    v.apply_routes(a,s,t,.02)
    assert torch.equal(before[:,:,:,:8],a[:,:,:,:8])
    assert torch.equal(before[:,:,21:],a[:,:,21:])
    assert torch.equal(before[:,:,:,9],a[:,:,:,9])
    assert (a[:,:,:19,10]==3).all() and (a[:,:,19:,10]==0).all()
    assert (a[:,:,:21,8]==1).all() and (a[:,:,:21,11]==1).all()
    # A later target revision must not change either action at the first latch.
    assert torch.equal(a[:,0,:,10:],a[:,1,:,10:])


def test_cpp_python_route(tmp_path):
    src=tmp_path/'run.cpp'
    src.write_text(r"""
#include "pp_hand_router.hpp"
#include <iostream>
int main(){
  std::vector<int> q(6*a3_pingpong::HandRouter::kCells), l(18);
  for(auto& x:q)std::cin>>x;
  for(auto& x:l)std::cin>>x;
  a3_pingpong::HandRouter r; r.load(q,l);
  int p,h;
  double y,z,vx,vy,vz,t;
  while(std::cin>>y>>z>>vx>>vy>>vz>>t>>p>>h)
    std::cout<<r.choose(y,z,vx,vy,vz,t,p,h)<<'\n';
}""")
    binpath=tmp_path/'route'
    subprocess.run(['g++','-I',str(CPP),'-std=c++17','-O2',str(src),'-o',str(binpath)],check=True)
    g=np.random.default_rng(17)
    s,l=v.table()
    x=g.uniform([-1.02,.70,.4,-1.,-.5],[.75,1.76,3.,1.,1.],(20000,5))
    x[:5]=[-.275,1.25,2.,0.,0.]
    t=g.uniform(.1,.7,len(x))
    p=g.integers(0,3,len(x))
    h=g.choice([-1,1],len(x))
    ans=v.choose(s,l,x,t,p,h)
    text=' '.join(map(str,np.r_[s.ravel(),l.ravel()]))+'\n'
    text+='\n'.join(' '.join(map(str,[*r,f,int(a),int(b)])) for r,f,a,b in zip(x,t,p,h))
    scores=subprocess.check_output([str(binpath)],input=text,text=True)
    np.testing.assert_array_equal(ans,np.fromstring(scores,sep=' ',dtype='i4'))
    assert (ans!=0).any()


def test_grip_and_pitch():
    x=torch.eye(3).repeat(2,1,1)
    y=x.clone()
    y[1]=torch.diag(torch.tensor([-1.,1.,-1.]))
    assert torch.equal(x[:,:,1],y[:,:,1])
    g=v.grip_score(x,y,torch.tensor([0.,0.,.21]))
    assert g[0]==1 and g[1]<.05
    gates={k:torch.ones(2) for k in ('hand_locked','stroke_reference','goal_visible')}
    gates.update(prior_contact=torch.zeros(2),in_hold=torch.zeros(2),obs_tts=torch.ones(2)*.04)
    score=torch.ones(2)
    assert v.grip_mix(score,x,y,torch.tensor([0.,0.,.21]),gates)[1]<.8
    for key,val in [('hand_locked',-7),('goal_visible',0),('stroke_reference',0),('in_hold',1),('prior_contact',1)]:
        assert torch.equal(score,v.grip_mix(score,x,y,torch.tensor([0.,0.,.21]),
                                            {**gates,key:torch.full((2,),val)}))
    cmd=torch.tensor([[2.,0.,0.]]*2)
    n=torch.tensor([[.98,0.,-.2],[.98,0.,.2]],requires_grad=True)
    r=v.tracking(n,cmd,cmd,torch.zeros(2))
    assert r[0]<r[1] and (r<=1.2).all()
    assert torch.isfinite(torch.autograd.grad(r.sum(),n)[0]).all()
    goal=cmd/2.
    torch.testing.assert_close(old(goal,cmd,cmd,torch.zeros(2)),v.tracking(goal,cmd,cmd,torch.zeros(2)))


def test_refit_integrity(tmp_path,monkeypatch):
    root=tmp_path/"v13_approach"
    root.mkdir()
    monkeypatch.setattr(v,"ASSETS",tmp_path)
    bank=tmp_path/'v12_bank.json'
    bank.write_text(json.dumps(dict(files={'test.npz':'hash'})))
    base=v.file_sha(bank)
    ids=np.arange(18,dtype='i8')
    fam=np.array([1,3,5]*6,dtype="i1")
    path=root/'test.npz'
    idx=root/'index.json'
    params=np.ones((18,17),dtype='f4')
    def store():
        np.savez(path,row=ids,family=fam,params=params,source_sha256="hash")
        idx.write_text(json.dumps(dict(schema=1,mode='approach',bank=base,teachers={'test.npz':v.file_sha(path)})))
        return v.file_sha(idx)
    valid=store()
    for split in ('heldout','train'):
        mask=((ids*2654435761%2**32)%5==0)==(split=='heldout')
        n=mask.sum()
        old=np.zeros((n,6,17),'f4')
        old[:,:,:10]=1
        flights=types.SimpleNamespace(split=split,available=np.ones((n,6),bool),
                    data={'row':ids[mask][::-1],'codes':fam[mask][::-1,None],'parameters':old})
        assert v.attach_refit(flights,valid,base,'approach',tmp_path)==n
        assert (old[np.arange(n),fam[mask][::-1]]==1).all()
        assert np.count_nonzero(old[:,:,10:])==n*7
        with pytest.raises(ValueError):
            v.attach_refit(flights,'invalid',base,'approach',tmp_path)
    params[:,0]=2
    bad=store()
    with pytest.raises(ValueError,match="strike pose"):
        v.attach_refit(flights,bad,base,'approach',tmp_path)
    path.write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='checksum'):
        v.attach_refit(flights,bad,base,'approach',tmp_path)


def test_site_alignment_only_active_backhands():
    lock=torch.tensor([2,4,6,1,3,5,-8,0,4,4,4,4,4,4],dtype=torch.float)
    n=len(lock)
    pos=torch.tensor([[.58,-.11,1.2]]).repeat(n,1)
    normal=torch.tensor([[1.,0.,0.]]).repeat(n,1)
    tape=dict(hand_locked=lock,public_face_sign=-torch.ones(n),goal_visible=torch.ones(n),
              prior_contact=torch.zeros(n),in_hold=torch.zeros(n),obs_tts=torch.zeros(n))
    tape['goal_visible'][8]=0
    tape['public_face_sign'][9]=1
    tape['prior_contact'][10]=1
    tape['in_hold'][11]=1
    tape['obs_tts'][12]=.15
    tape['obs_tts'][13]=-.02
    initial=pos.clone()
    adjusted,share=v.backhand_site_target(pos,normal,tape)
    assert torch.equal(pos,initial)
    torch.testing.assert_close(adjusted[:3],initial[:3]-.0336*normal[:3])
    assert torch.equal(initial[3:],adjusted[3:])
    e=torch.tensor([0.,.12,.12],requires_grad=True)
    peak=torch.exp(-(e/.045).square())
    blend=v.center_kernel(peak,e.square(),torch.tensor([1.,1.,0.]),.10)
    assert blend[0]==1 and blend[2]==peak[2]
    grad=torch.autograd.grad(blend.sum(),e)[0]
    assert grad[1]<grad[2]<0 and torch.isfinite(grad).all()


def test_sequence_no_incentive_on_disagreement():
    rot=torch.eye(3).repeat(4,1,1)
    other=torch.diag(torch.tensor([-1.,1.,-1.])).repeat(4,1,1)
    public=torch.tensor([[.58,.1,1.2]]).repeat(4,1)
    cmd=torch.tensor([[2.,.1,.1]]).repeat(4,1)
    tape=dict(hand_locked=torch.tensor([4,4,2,1]),stroke_reference=torch.ones(4),goal_visible=torch.ones(4),
              prior_contact=torch.zeros(4),in_hold=torch.zeros(4),obs_tts=torch.ones(4)*.06,
              tvel=cmd,tpos=public,obs_tvel=cmd.clone(),obs_tpos=public.clone())
    tape['obs_tpos'][1,2]+=.15
    tape['obs_tvel'][2,0]+=1.
    value=v.grip_mix(torch.ones(4),rot,other,torch.tensor([.21,.03,.03]),tape,sequence=True)
    assert value[0]<.8 and (value[1:]==1.).all()


def test_sequence_rejects_compensating_losses():
    fixtures=np.full((4,2,6),5,dtype='i1')
    fixtures[0,0,1]=1
    fixtures[0,1,0]=1
    fixtures[1,0,0]=0
    fixtures[1,1,0]=4
    fixtures[2,0,0]=1
    fixtures[2,1,0]=3
    fixtures[3,0,2]=4
    assert v.safe_probes(fixtures[:,0],fixtures[:,1]).tolist()==[False,False,False,True]
    with pytest.raises(ValueError,match="probes"):
        v.validate_probes(fixtures,4)
    v.validate_probes(fixtures[-1:],1)
    fixtures[-1,0,0]=7
    with pytest.raises(ValueError,match="probes"):
        v.validate_probes(fixtures[-1:],1)
    assert v.supervision_metadata({})=={}
    with pytest.raises(ValueError):
        v.supervision_metadata(dict(v13_refit='sequence',v13_refit_sha256='wrong'))
    m=v.supervision_metadata(dict(v13_refit='sequence',v13_refit_sha256='a'*64,v13_center=True))
    assert m['ft48_v13_teacher_mode']=='sequence' and m['ft48_v13_center']=='1'
