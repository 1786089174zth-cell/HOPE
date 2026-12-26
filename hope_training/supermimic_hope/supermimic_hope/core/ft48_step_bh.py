"""Optional rightward backhand example within the ordinary backhand command.

The actor/deployment packet stays at public code 2. Motion 9 is a private
style label, just like the reference pose. No target or notice is replaced.
"""
import numpy as np
import torch
from . import ft48_teacher_p0 as p0, ft48_b as b

PATH = p0.ROOT.with_name("v14_right_bh_trial.npz")
SHA = "833ce2e71c302cb409e59db59efbf395f01cc2a58c93d8f761c7f5714946a794"

def verify(cfg):
    if (b.sha(PATH) != SHA or cfg.right_bh_trial != SHA or
            cfg.teacher_p0_sha256 != p0.DIGEST or cfg.p0_fixed_velocity or
            cfg.ft166_virtual_landing or cfg.step_reach != 2. or cfg.step_reach_std != .15):
        raise ValueError("Right-step teacher, reward or baseline mismatch")

def attach(t):
    verify(t.cfg)
    if t.b_eval or t.cfg.planner_replay_split != "train":
        raise ValueError("Training references cannot be attached to evaluation")
    with np.load(PATH,allow_pickle=False) as f:
        a=dict(f)
    n=len(a["idx"])
    if not n or len(np.unique(a["idx"]))!=n or a["y"].shape!=(n,140,75) or not np.isfinite(a["y"]).all():
        raise ValueError("Invalid backhand trajectory dimensions")
    if (np.any(a["route"][:,1]!=2) or np.any(a["route"][:,2]<17)
            or np.any(a["shift"]<20) or np.any(a["home_err"]>=3)
            or np.any(a["score"]<1176) or np.any(a["nonface"])):
        raise ValueError("Invalid step reference")
    dev=t.b_fixed.device
    for stream,name in [(False,"fixed"),(True,"stream")]:
        mask=a["stream"]==stream
        tab=getattr(t,"b_"+name)
        source=getattr(t,"p0_src_"+name)
        indices=a["slot"][mask]
        if len(indices)!=len(np.unique(indices)) or np.any(indices<0) or np.any(indices>=len(tab)-1):
            raise ValueError("Bad step slot")
        ids=torch.as_tensor(indices,device=dev)
        raw=np.asarray(t.causal.raw_rows if stream else t.raw_bank_rows)
        row=t.causal.rows[ids] if stream else ids
        if (not np.array_equal(a["raw"][mask],raw[indices])
                or not np.array_equal(a["route"][mask],tab[ids].cpu().numpy())
                or not np.array_equal(a["q"][mask],t.q_pos[row].cpu().numpy())
                or not np.array_equal(a["cmd"][mask],t.q_vel[row].cpu().numpy())
                or not np.array_equal(a["src"][mask],source[ids].cpu().numpy())):
            raise ValueError("Incompatible baseline reference for right step")
        address=torch.zeros(len(tab),device=dev,dtype=torch.int64)
        address[ids]=torch.as_tensor(np.flatnonzero(mask)+1,device=dev)
        setattr(t,"bh9_"+name,address)
    t.bh9_ref=torch.as_tensor(a['y'],device=dev)
    t._m["bh9"]=torch.zeros(5,device=dev)

def address(t,stream,trace,row):
    return torch.where(stream,t.bh9_stream[trace],t.bh9_fixed[row.clamp_max(t.professor_count)])

def overlay(t,tape,ref,gate,code):
    # A missing row can appear in the unfiltered physical draw. Never put the
    # experimental poses in the certified teacher pool or the redraw tables.
    j=address(t,t.causal_active,t.causal_id,t.row)
    active=(j>0) & gate & (code==2)
    tape["bh9_reference"]=active.float()
    tape["stroke_reference"]=torch.where(active,torch.ones_like(tape["stroke_reference"]),tape["stroke_reference"])
    candidate=t.bh9_ref[(j-1).clamp_min(0),t.k.clamp(0,139)]
    return torch.where(active[:,None],candidate,ref)

def reach(cfg,tape,foot_xy,target_xy):
    away=(foot_xy-target_xy).square().sum(-1).mean(-1)
    return cfg.step_reach * tape["bh9_reference"] * (torch.exp(-away/cfg.step_reach_std**2)-1.)

def record(t,tape,strike,done,outcomes):
    use=tape["bh9_reference"].bool()
    t._m["bh9"]+=torch.stack((use, use & strike, use & done,
        use & done & outcomes[:,1].bool(),use & done & outcomes[:,2].bool())).float().sum(1)

def report(t,out):
    v=t._m["bh9"]
    for k,n in zip(("reference_frames","reference_strikes","finished_on_reference",
                    "contacts_on_reference","legal_on_reference"),v.clone()):
        out["bh9/"+k]=n
    v.zero_()
