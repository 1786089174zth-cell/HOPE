"""Training-only V13 C references. B owns all public signals, routing and resets."""
from pathlib import Path
import json

import numpy as np
import torch

from . import ft48_b as b
from .ft48_c_recovery import StepRecovery

ROOT = b.ROOT.with_name("v13_c")
DIGEST = "804288558810db5b334c776ea5a2547c869a5f0738e5075292ac700c9789e10c"
FIELDS = np.array([26,31,35,37,39,41,43,57,62,66,68,70,72,74])


def verify(cfg):
    if cfg.v13_b_sha256 != b.DIGEST or cfg.v13_c_sha256 != DIGEST:
        raise ValueError("Wrong C/B combination")
    if b.sha(ROOT/"manifest.json") != DIGEST:
        raise ValueError("C manifest mismatch")
    m = json.loads((ROOT/"manifest.json").read_text())
    if (m["schema"],m["parent"],m["catalogue"],m["n_short"],m["n_long"]) != (
            1,b.DIGEST,466876,3222,127374):
        raise ValueError("C metadata mismatch")
    for name, expected in m["files"].items():
        if b.sha(ROOT/name) != expected:
            raise ValueError("C asset mismatch: " + name)
    return m


def _read(name):
    with np.load(ROOT/name,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


class Preparation:
    """Rows are indexed by B's verified 1-based teacher keys. Missing keys are masked."""
    def __init__(self, m, device):
        short = _read("compact.npz")
        long = _read("bridge.npz")
        ns, nl = m["n_short"], m["n_long"]
        # index 0 never selects a teacher. -1 is a missing mapping.
        index = np.full((m["catalogue"]+1,2),-1,np.int64)
        for col, data, dims in [(0,short,(ns,22,14)),(1,long,(nl,3,5,14))]:
            if (data['row'].shape!=(dims[0],) or data["values"].shape!=dims or
                data["values"].dtype!=np.float32 or not np.isfinite(data["values"]).all()
                or not np.array_equal(data["cols"],FIELDS)):
                raise ValueError("Invalid C pose array")
            row = data['row']
            if row.min()<0 or row.max()>=m["catalogue"] or len(np.unique(row))!=len(row):
                raise ValueError("Invalid C mapping")
            index[row+1,col]=np.arange(len(row))
        if np.any((index>=0).all(axis=1)):
            raise ValueError("C short and long must be disjoint")
        ks = long["ks"].astype(np.int64)
        if (ks.shape!=(nl,3) or ks.min()<1 or ks.max()+4>=54 or
            (np.diff(ks,axis=1)<0).any() or not np.isin(short["cut"],[2,3]).all()):
            raise ValueError("Invalid C phase bounds")
        with np.load(b.ROOT/"index.npz",allow_pickle=False) as src:
            if (not src['stream'][long['row']].all()
                or not np.array_equal(60-ks[:,2],src['ticks'][long['row']])
                or not np.isin(src['code'][short['row']],[2,5]).all()):
                raise ValueError("C teachers disagree with B labels or clocks")
        def tensor(x):
            return torch.as_tensor(x,device=device)
        self.lookup=tensor(index)
        self.starts=tensor(ks)
        self.cols=tensor(FIELDS)
        self.cut=tensor(short['cut'])
        self.short=tensor(short['values'])
        self.long=tensor(long['values'].reshape(nl,15,14))

    def apply(self, ref, key, k, visible, hand_ready, taught):
        # Current and earlier public events only. Later locks supersede earlier ones.
        s, l = self.lookup[key].unbind(1)
        si, li = s.clamp_min(0), l.clamp_min(0)
        st = self.starts[li]
        ds, dh, dc = (k[:,None]-st).unbind(1)
        use_hand = (dh>=0) & hand_ready
        use_style = (dc>=0) & taught
        age = torch.where(use_style,dc,torch.where(use_hand,dh,ds))
        block = torch.where(use_style,10,torch.where(use_hand,5,0))
        # Never replay a later event's samples if a packet or lock is missing.
        allowed = ((dh<0) | hand_ready) & ((dc<0) | taught)
        use_long = (l>=0) & visible & allowed & (age>=0) & (age<5)
        use_short = (s>=0) & visible & taught & (k>=39) & (k<60-self.cut[si])
        incoming = torch.where(use_long[:,None], self.long[li,block+age.clamp(0,4)],
                               self.short[si,(k-39).clamp(0,21)])
        changed = torch.where((use_long|use_short)[:,None], incoming, ref[:,self.cols])
        return ref.index_copy(1,self.cols,changed)


def attach(t):
    if t.cfg.planner_replay_split == "heldout":
        return
    if (not getattr(t,"b_enabled",False) or t.b_eval or t.dt!=.02 or
            t.cfg.retime_probability or not t.cfg.v13_mask_actor_radius):
        raise ValueError("C requires the original B training clock and actor interface")
    m=verify(t.cfg)
    t.c_preparation=Preparation(m,t.device)
    if t.cfg.v13_c_recovery:
        clips=_read("clips.npz")
        if (clips["clip"].shape!=(7,140,75) or not np.isfinite(clips["clip"]).all()
            or not np.allclose(clips["ready"],t.hold_ref.cpu().numpy(),atol=1e-6,rtol=0)):
            raise ValueError("Unexpected C recovery clips")
        t.c_recovery=StepRecovery(t.N,torch.as_tensor(clips["clip"],device=t.device),t.hold_ref)
    print("V13 C original",m["n_long"],"long",m["n_short"],"short, guarded recovery",
          t.cfg.v13_c_recovery,flush=True)


def overlay(t,public,tape):
    _,_,key,_,pending,_,teach = b.decision(t,public)
    native = (t.causal_pose==0) & (t.notice==t.causal.start[t.causal_id])
    fixed = t.shadow_ready & (t.row<t.professor_count) & (t.notice==t.b_leads[t.row])
    enabled = t.right_fresh & (t.hold==0) & torch.where(t.causal_active,native,fixed)
    visible = enabled & tape["goal_visible"].bool() & ~tape["in_hold"].bool()
    ref=t.c_preparation.apply(tape["ref"],key,t.k,visible,pending|teach,teach)
    if getattr(t,"v14_ref",None) is not None:
        from .ft48_v14 import reference
        ref = reference(t,public,tape,ref)
        if getattr(t,"p0_ref",None) is not None:
            from .ft48_teacher_p0 import apply as apply_p0
            ref = apply_p0(t,public,tape,ref)
    if getattr(t,"c_recovery",None) is not None:
        ref=t.c_recovery.compose(ref,tape["goal_visible"],tape["obs_tts"],tape["hand_locked"])
    # No reference-derived measurements are copied into the public command.
    tape["ref"]=ref
