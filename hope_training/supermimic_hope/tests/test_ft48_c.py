"""V13 C reference and state-machine checks. No network / optimizer."""
import os,json
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pytest
import torch
from supermimic_hope.core import ft48_c as c, ft48_b as b
from supermimic_hope.core.ft48_c_recovery import END,StepRecovery

def test_no_heldout_loader():
    x=SimpleNamespace(cfg=SimpleNamespace(planner_replay_split='heldout'))
    c.attach(x)
    assert not hasattr(x,'c_preparation') and not hasattr(x,'c_recovery')

def test_compact_and_long_masks():
    config=SimpleNamespace(v13_b_sha256=b.DIGEST,v13_c_sha256=c.DIGEST)
    m=c.verify(config)
    p=c.Preparation(m,'cpu')
    with np.load(c.ROOT/'compact.npz')as f:
        one=int(f['row'][0])+1
    with np.load(c.ROOT/'bridge.npz')as f:
        two=int(f['row'][0])+1
        start=int(f['ks'][0,0])
    key=torch.tensor([0,one,one,two,two,two])
    tr=torch.zeros(6,75)
    k=torch.tensor([40,40,59,start,start,60])
    mask=torch.tensor([True,True,True,False,True,True])
    out=p.apply(tr,key,k,mask,torch.ones_like(mask),torch.ones_like(mask))
    assert (out!=tr).any(dim=1).tolist()==[False,True,False,False,True,False]
    assert (out[:,np.setdiff1d(np.arange(75),c.FIELDS)]==0).all()
    config.v13_c_sha256='bad'
    with pytest.raises(ValueError):c.verify(config)

def test_guard_repeated_tape_and_partial_reset():
    with np.load(c.ROOT/'clips.npz')as z:
        lib=torch.from_numpy(z['clip']);rest=torch.from_numpy(z['ready'])
    n=8;ix=torch.arange(n);t=StepRecovery(n,lib,rest)
    before=torch.tensor([1,2,3,4,5,6,8,8])
    ref=lib[[0,1,2,3,4,5,6,6],66]
    flag=torch.ones(n,dtype=torch.bool)
    def arrive():
        t.advance(ix,torch.full((n,),67),dict(hand_locked=before,ref=ref,goal_visible=flag,obs_tts=-torch.ones(n)))
    arrive()
    assert (t.age==0).tolist()==[False,False,False,True,True,True,True,True]
    public=torch.tensor([3,3,3,3,3,3,4,-1])
    new=rest.expand(n,-1)
    def apply(tts):return t.compose(new,flag,torch.full((n,),tts),public)
    out=apply(.36)
    assert torch.equal(out,apply(.36))
    assert (out!=new).any(1).tolist()==[False,False,False,True,True,True,False,False]
    assert torch.equal(apply(.14),new)
    t.advance(ix[:0],None,dict(hand_locked=public,ref=out,goal_visible=flag,obs_tts=torch.full((n,),.36)))
    public[:]=3
    assert torch.equal(apply(.34)[6:],new[6:])
    arrive()
    assert (apply(.36)[6:]!=new[6:]).any(1).all()
    t.reset(ix[::2])
    assert (t.age[::2]==END).all() and (t.age[[3,5,7]]==0).all()

def test_mapped_swing_graph(tmp_path):
    import pytest
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from supermimic_hope.core.ft48_host_table import mapped_swing
    path = tmp_path/'swing.f32'
    f = torch.arange(1000,dtype=torch.float32).view(-1,20)
    f[0,0] = -0.
    f.numpy().tofile(path)
    with pytest.raises(ValueError):
        mapped_swing(path,51,'cuda:0')
    owner, table = mapped_swing(path,50,'cuda:0')
    idx = torch.tensor([0,25,49,0],device=table.device)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        a=table[idx]
    for i in (0,1,17,49):
        idx[0] = i
        g.replay()
        assert torch.equal(a.cpu().view(torch.int32),f[idx.cpu()].view(torch.int32))
    assert owner.is_pinned()
