"""Offline invariants of the B motor split. Transport-side checks run upstream."""
import json
from pathlib import Path
import numpy as np
from pytest import raises
import torch
from types import SimpleNamespace
from supermimic_hope.core import ft48_b as b, ft48_b_profiles as profiles, ft48_region as r

ROOT=Path(__file__).resolve().parents[1]
def test_protocol_is_versioned():
    task=json.loads((ROOT/"configs/ft48_v12_fresh_s17.json").read_text())["task"]
    task.update(json.loads((ROOT/"configs/ft48_v13_b_candidate.json").read_text())["task"])
    assert r.metadata(task)["ft48_v13_b"] == b.ROUTE
    assert r.metadata(task)["ft48_v13_right_version"] == "2"
    old=r.metadata(dict(task,v13_b_sha256=""))
    assert "ft48_v13_b" not in old and old["ft48_v13_right_version"]=="1"
    with raises(ValueError):
        b.metadata(dict(task,v13_b_sha256="x"))

def test_plane():
    plane=b.Plane()
    a=plane.proposal([-26,0,14,31,34,36,49,49,50,64,65],[110,110,104,136,126,126,106,93,144,100,145])
    assert a.tolist()==[4,6,2,3,2,3,1,2,3,1,5]
    assert plane.commit(np.array([2,1,5,4]),np.array([3,3,5,6]),[False,False,True,False]).tolist()==[2,3,8,6]

def test_locks():
    e=np.zeros((2,61,12),dtype=np.float32)
    e[0,:24,9]=1
    e[0,:22,8]=1
    e[0,:19,10]=3
    e[0,:,1:3]=[-.41,1.28]
    e[0,21,1:3]=[-.32,1.28]
    e[0,0,1:3]=[.4,1.1]
    h,s,w,t=b.public_locks(e)
    assert (h[0],s[0],w[0],t[0])==(2,3,3,18)
    assert (h[1],s[1],w[1],t[1])==(0,0,0,-1)
    # The first hand decision dominates a contradictory style revision.
    assert b.Plane().commit(h,s).tolist()==[2,0]

def test_pending_and_guards():
    n=6
    tab=torch.tensor([[2,2,19,1],[3,3,18,2],[5,8,18,0]]*2)
    zero=torch.zeros(n,dtype=torch.long)
    yes=zero==0
    t=SimpleNamespace(causal_active=yes,causal_id=torch.arange(n),b_stream=tab,
        b_fixed=tab,row=zero,professor_count=1,causal_pose=zero.clone(),notice=zero.clone(),
        causal=SimpleNamespace(start=zero),shadow_ready=yes,b_leads=zero,right_fresh=yes.clone(),
        hold=zero.clone(),k=zero+60)
    e=torch.zeros(n,12)
    e[:,8:11]=1
    e[0,10]=0
    e[3,9]=0
    t.causal_pose[4]=1
    t.right_fresh[5]=False
    tape={k:zero.float() for k in ["hand_locked","family","sign","public_face_sign","stroke_reference"]}
    b.overlay(t,e,tape)
    assert tape["hand_locked"].tolist()==[-8,3,8,0,0,0]
    assert tape["stroke_reference"].tolist()==[0,1,0,0,0,0]
    t.notice += 1
    assert not b.decision(t,e)[-2].any()

def test_planner_roundtrip(tmp_path):
    stream=json.loads((profiles.CONFIG/'ft48_v13_b/streaming.json').read_text())
    profiles.write(tmp_path,stream)
    profiles.check(tmp_path,stream)
    assert 'adaptive_first_valid: false' in (tmp_path/'native/model21800_flight_packetizer.yaml').read_text()
    assert 'adaptive_first_valid: true' in (tmp_path/'streaming/model21800_flight_packetizer.yaml').read_text()
    stream['hope_planner']['ros__parameters']['swing_side_split_y']=-.34
    with raises(ValueError):
        profiles.check(tmp_path,stream)

def test_b_warp_handoff_without_training():
    import os
    import pytest
    if os.getenv("FT48_B_GPU_TEST") != "1":
        pytest.skip("requires original replay input and Warp device")
    import train
    from evaluate import from_dict
    from supermimic_hope.core.trainer import FourStrokeTask, TrainCfg, WarpSim
    config = json.loads((ROOT/"configs/ft48_v12_fresh_s17.json").read_text())
    config["task"].update(json.loads((ROOT/"configs/ft48_v13_b_candidate.json").read_text())["task"])
    cfg = from_dict(TrainCfg,config)
    sim=WarpSim(6144,cfg.device,cfg.sim,seed=17)
    t=FourStrokeTask(sim,cfg.task,seed=17)
    t.set_training_iteration(30000)
    ids=torch.arange(t.N,device=cfg.device)
    t.reset(ids,initial=True)
    assert t.b_enabled and not t.b_eval
    t.hold.zero_()
    t.wait.fill_(-1)
    t.k.fill_(65)
    before=t.flight_serial.clone()
    state=sim.state().clone()
    for _ in range(7):
        t.advance()
        x=t.tape()
        assert torch.isfinite(x["ref"]).all()
        assert torch.isfinite(x["obs_tvel"]).all()
        changed=before!=t.flight_serial
        assert not (changed & t.right_fresh).any()
        assert not (changed & b.decision(t,t._causal_tick())[-2]).any()
        assert not (x['hand_locked']==7).any()
    print('B handoffs',int(changed.sum()),'peak MiB',torch.cuda.max_memory_allocated()/2**20)
    assert .35 < changed.float().mean() < .45
    torch.testing.assert_close(sim.state(),state)
