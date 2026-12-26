"""Opt-in local V13 teacher catalogue. Never consulted for observations or routing."""
import numpy as np
import torch
from .mixed_six import ASSETS
from .ft48_v13 import file_sha, safe_probes
from .ft48_direct import use_direct

PATH = ASSETS / 'v13_region' / 'shadow-train.npz'

# Pin an additional catalogue without changing the original entry point or previews.
SIX_CANDIDATE = "7672f70a511a014668a459036e525e2136a02f652ae8a725f40b423093268246"

def check_candidate(cfg):
    if (cfg.v13_shadow_sha256 != SIX_CANDIDATE or not cfg.v13_mask_actor_radius
            or cfg.v13_refit != "professor" or cfg.retime_probability
            or cfg.v13_s3_preview or cfg.v13_whole_preview):
        raise ValueError("Six-motion candidate requires the original clock and masked observations")
    path = PATH.with_name("whole-repair.npz")
    if file_sha(path) != SIX_CANDIDATE:
        raise ValueError("Wrong six-motion candidate digest")
    with np.load(path, allow_pickle=False) as values:
        data = dict(values)
    for name, value in [("region", cfg.v13_region_sha256), ("bank", cfg.v12_bank),
                        ("professor", cfg.v13_refit_sha256)]:
        if str(data[name]) != value:
            raise ValueError("Mismatched candidate parent " + name)
    validate_batches(data)
    # Historical direct references shortened to lock, never a change in the Actor clock.
    timed = data["retime"]
    if (not np.isin(data["fam"], range(6)).all()
            or not (data["direct"] & data["stream"])[timed].all()
            or not (data["lock"][timed] < data["lead"][timed]).all()
            or not np.allclose(data["label"][timed, 20], data["lock"][timed], atol=1e-6, rtol=0)):
        raise ValueError("Unexpected family or retiming")
    return int(len(data["slot"]))


def attach(t, path=PATH):
    cfg=t.cfg
    if cfg.planner_replay_split!='train':
        return
    if not cfg.v13_mask_actor_radius or not cfg.v13_region_sha256 or cfg.v13_refit!='professor':
        raise ValueError('Shadow teachers require the matching masked V13 recipe')
    if cfg.v13_shadow_sha256 == SIX_CANDIDATE and path == PATH:
        check_candidate(cfg)
        path = PATH.with_name("whole-repair.npz")
    if file_sha(path)!=cfg.v13_shadow_sha256:
        raise ValueError('Shadow asset checksum')
    with np.load(path,allow_pickle=False) as f:
        z=dict(f)
    if str(z['region'])!=cfg.v13_region_sha256 or str(z['bank'])!=cfg.v12_bank or str(z['professor'])!=cfg.v13_refit_sha256:
        raise ValueError('Shadow parent bank differs')
    validate_batches(z)
    install(t,z)

def validate_batches(z):
    """Recheck both selection batches. Index zero is the unperturbed flight."""
    missing = z['restore']
    n = len(missing)
    if missing.dtype != bool or missing.shape != (n,):
        raise ValueError('Invalid restore mask')
    for key in ('blind', 'second', 'third'):
        test = z[key]
        if (test.shape != (n,2,257) or (test[:,1,0] != 5).any()
                or (test[missing,0] != -1).any() or (test[~missing,0] < 0).any()
                or (test[:,1] < 0).any() or (test > 5).any()):
            raise ValueError('Missing collision records')
        legal = (test[:,:,1:] == 5).sum(axis=2)
        hand = (test[:,:,1:] == 4).sum(axis=2)
        pass_pair = (legal[:,1] >= legal[:,0]) & (hand[:,1] <= hand[:,0])
        pass_new = (legal[:,1] >= 240) & (hand[:,1] == 0)
        if not np.where(missing, pass_new, pass_pair).all():
            raise ValueError('Collision regression')

def install(t,z):
    dev=t.q_family.device
    stream=z['stream'];f=z['fam'];s=z['slot'];row=z['row'];p=z['p'];l=z['label']
    dr=z['direct'];n=len(s)
    if not n or stream.dtype!=bool or dr.dtype!=bool or not np.isin(f,range(6)).all():
        raise ValueError('Shadow family')
    if (l.shape!=(n,22) or p.shape!=(n,17) or not np.isfinite(p).all() or not np.isfinite(l).all()
        or (p[dr]!=0).any() or (l[~dr]!=0).any() or not (l[dr,20]>=.16).all() or not (l[dr,20]<=1.0001).all()
        or (s<0).any() or (row<0).any() or (row>=len(t.q_family)).any()):
        raise ValueError('Invalid shadow IK')
    restore=z['restore'];pr=z['probe'];bl=z['blind']
    if (pr.ndim!=3 or pr.shape[:2]!=(n,2) or bl.shape!=(n,2,257)
        or not (pr[:,1,0]==5).all() or not (bl[:,1,0]==5).all()
        or not safe_probes(pr[~restore,0],pr[~restore,1]).all() or not (pr[restore,1]==5).all()
        or not z['qualified'].all() or z['prior'].any()):
        raise ValueError('Unqualified shadow reference')
    for k in [False,True]:
        sel=stream==k;u=s[sel];r=row[sel]
        size=len(t.causal.rows) if k else t.professor_count
        if (u>=size).any() or len(np.unique(u))!=len(u):
            raise ValueError('Wrong or repeated source slot')
        slots=torch.as_tensor(u,dtype=torch.long,device=dev)
        rows=t.causal.rows[slots] if k else slots
        raw=t.causal.raw_rows[u] if k else t.raw_bank_rows[u]
        if not np.array_equal(rows.cpu().numpy(),r) or not np.array_equal(raw,z['raw'][sel]):
            raise ValueError('Wrong source row')
        if k:
            expected=t.v12_events[t.v12_ticks[0,slots,0].long(),10].long()-1
            q=torch.cat([t.q_pos[rows],t.causal.incoming[slots],t.causal.contact_offset[slots,None]],1)
            lead=t.causal.notice_lead[slots]
            cy=t.v12_sampler.center[slots]
            events=t.v12_events[t.v12_ticks[0,slots].long()]
            tick=torch.arange(events.shape[1],device=dev)[None]
            accepted=(events[:,:,9]>0)&(events[:,:,10]==expected[:,None]+1)&(events[:,:,8]==1-2*(expected[:,None]%2))
            first=torch.where(accepted,tick,-1).amax(1)
            if not (accepted==(tick<=first[:,None])).all() or np.any(l[sel,20]>first.cpu().numpy()*t.dt+1.e-6):
                raise ValueError('Inconsistent public timing')
        else:
            code=t.region_codes[0,rows].long()
            expected=torch.where(code>0,code-1,t.q_family[rows])
            q=torch.cat([t.q_pos[rows],t.q_vin[rows],t.q_spin[rows],torch.zeros((len(rows),1),device=dev)],1)
            lead=t.q_lead[rows];cy=torch.full_like(lead,-.34)
            if not np.allclose(l[sel&dr,20],z['lead'][sel&dr],atol=1e-6,rtol=0):
                raise ValueError('Fixed teacher timing mismatch')
        for key,x in dict(q=q,fam=expected,center=cy,cmd=t.q_vel[rows],lead=lead,base=t.q_family[rows]).items():
            if not np.array_equal(x.cpu().numpy(),z[key][sel]):
                raise ValueError('Wrong teacher inputs: '+key)
    def tensor(x):return torch.as_tensor(x,device=dev)
    def mapping(which,size):
        a=np.zeros(size+1,np.int64);a[s[stream==which]]=1+np.flatnonzero(stream==which)
        return tensor(a)
    t.shadow_fixed=mapping(False,t.professor_count)
    t.shadow_stream=mapping(True,len(t.causal.rows))
    t.shadow_ready=torch.zeros_like(t.causal_active)
    t.shadow_code=tensor(np.r_[-1,f].astype(np.int64))
    t.shadow_direct=tensor(np.r_[False,dr])
    t.shadow_label=tensor(np.vstack((np.zeros((1,22),'f4'),l)).astype('f4'))
    start=len(t.teacher_params)
    a=np.zeros(n+1,np.int64);a[1+np.flatnonzero(~dr)]=np.arange(start,start+sum(~dr))
    t.shadow_pair=tensor(a)
    t.teacher_params=torch.cat((t.teacher_params,tensor(p[~dr].astype('f4'))))
    t.forehand_lift=torch.cat((t.forehand_lift,t.forehand_lift.new_zeros(sum(~dr))))
    t.shadow_enabled=True

def index(t, row, family, public):
    """Only committed public commands in the certified starting pose and notice mode."""
    fixed=t.shadow_ready & (t.notice==t.q_lead[row])
    locked=((t.causal_pose==0)&(t.notice==t.causal.start[t.causal_id])&(public[:,9]>0)&(public[:,10]==family+1)
            &(public[:,8]==1-2*(family%2)))
    i=torch.where(t.causal_active,t.shadow_stream[t.causal_id],
                  t.shadow_fixed[row.clamp_max(t.professor_count)])
    valid=(family==t.shadow_code[i]) & torch.where(t.causal_active,locked,fixed)
    return torch.where(valid,i,0)

def reference(t, public, family, ref, true, in_hold):
    i=index(t,t.row,family,public)
    return use_direct(ref,t.hold_ref,t.stroke_joints,t.soft_lo,t.soft_hi,
                      t.shadow_label[i],true,t.shadow_direct[i]&~in_hold.bool())
