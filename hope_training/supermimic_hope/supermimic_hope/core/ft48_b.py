import numpy as np
from dataclasses import dataclass
@dataclass(frozen=True)
class Plane:
    mid:float=47.
    lowhigh:float=35.
    high:float=30.
    def __post_init__(self):
        if not (35<=self.mid<=65 and 10<=self.high<=self.lowhigh<=self.mid):
            raise ValueError("Invalid motor boundaries")
    def proposal(self,right,height):
        x,z=np.broadcast_arrays(np.asarray(right,float),np.asarray(height,float))
        # Half-open labels, evaluate on the same float32 HOME metres as the motion wire.
        edge=np.where(z>=135,self.high,self.lowhigh)
        cut=np.where(z>=95,self.mid,52.)
        val=np.select([x< -25,x<10,x>=65,(z>=125)&(z<140)&(x<edge),z>=125,x<cut],[4,6,5,2,3,2],default=1)
        return np.where(np.isfinite(x)&np.isfinite(z),val,0).astype('i1')
    def packet(self,y,z):
        return self.proposal(-100*np.asarray(y,'f4').astype(float),100*np.asarray(z,'f4').astype(float))
    def commit(self,hand,stroke,reviewed_step=False):
        # The hand packet may precede the stroke packet. No post-lock swap.
        motor=np.where(sign(hand)==sign(stroke),stroke,hand)
        motor=np.where((motor==5)&reviewed_step,8,motor)
        return np.where((hand!=0)&(stroke!=0),motor,0).astype('i1')
def sign(code):
    a=np.asarray(code)
    return np.where(a==0,0,np.where((a==8)|(a%2==1),1,-1)).astype('i1')

import hashlib
import json
import torch
from . import mixed_six, ft48_right

ROOT = mixed_six.ASSETS / "v13_b"
ROUTE = "home-47-35-30-v1"
DIGEST = "9e662e250ceaaa8eaf2da36f6aec75f6606e6dc6c720aaa1edd374b0e3a2e2f6"

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def verify(cfg):
    if cfg.v13_b_sha256 != DIGEST or sha(ROOT/"bank.json") != DIGEST:
        raise ValueError("Unexpected B manifest")
    m = json.loads((ROOT/"bank.json").read_text())
    if m["schema"] != 1 or m["n"] != 466876 or m["cut"] != 110:
        raise ValueError("Unexpected B dimensions")
    for name, expected in m["files"].items():
        if sha(ROOT/name) != expected:
            raise ValueError("Changed B asset " + name)
    return m

def metadata(task):
    if not task.get("v13_b_sha256"):
        return {}
    if task["v13_b_sha256"] != DIGEST or not task.get("v13_right_sha256"):
        raise ValueError("Incompatible routing asset")
    return {"ft48_v13_b": route_name(task)}

LOW_ROUTE = "home-47-35-30-lowdrive-v2"
LOW_BUNDLE = "d3e0cef7af57a79cf41eea8b592464301e2cef3d2e3c0f4221c66c3b56100e09"

def route_name(task):
    return LOW_ROUTE if task.get("teacher_p0_sha256") == LOW_BUNDLE else ROUTE

def hand_offer(code,y,z,vx,vz,lead):
    # Metres in the HOME frame. Velocity is the requested blade velocity.
    # Apply once, using only the first accepted hand packet, before the stroke latch.
    y,z,vx,vz,lead = (np.asarray(a,dtype="f4").astype(float) for a in (y,z,vx,vz,lead))
    r,h = -100.*y,100.*z
    ok = ((code==2) & (r>=47.) & (r<52.) & (h>=85.) & (h<95.)
          & np.isfinite(vx) & np.isfinite(vz) & np.isfinite(lead)
          & (vx>=1.9) & (vz<=0.) & (lead>=.30))
    return np.where(ok,1,code).astype("i1")

def public_locks(e, low=False):
    # Tables are indexed by remaining ticks, highest visible tick arrives first.
    visible = (e[:,:,9] > 0) & (e[:,:,8] != 0)
    styled = visible & (e[:,:,10] > 0)
    idx = np.arange(e.shape[1])
    hand = np.where(visible, idx, -1).max(1)
    stroke = np.where(styled, idx, -1).max(1)
    line = np.arange(len(e))
    h = e[line,hand.clip(min=0)]
    a = e[line,stroke.clip(min=0)]
    p = Plane()
    offer = p.packet(h[:,1],h[:,2])
    if low:
        lead = h[:,6].astype(float) + hand*.02
        offer = hand_offer(offer,h[:,1],h[:,2],h[:,3],h[:,5],lead)
    return (np.where(hand >= 0, offer, 0),
            np.where(stroke >= 0, p.packet(a[:,1],a[:,2]), 0),
            np.where(stroke >= 0, a[:,10], 0), stroke)

def routes(t, stream, rules):
    # Precompile the two independent causal lookups, including unseen eval rows.
    # No private teacher, row preference or final target participates in this choice.
    low = getattr(t.cfg,"teacher_p0_sha256","") == LOW_BUNDLE
    x = ft48_right.public_source(t, stream)
    step = ft48_right.choose(x, stream, **rules) == 8
    if stream:
        batches = [public_locks(t.v12_events[part.long()].cpu().numpy(), low)
                   for part in t.v12_ticks[0].split(4096)]
        hand, style, wire, tick = [np.concatenate(p) for p in zip(*batches)]
        step &= wire == 5
    else:
        hand = style = Plane().packet(x[:,1], x[:,2])
        if low:
            hand = hand_offer(hand,x[:,1],x[:,2],x[:,3],x[:,5],x[:,6])
        tick = np.rint(x[:,6].astype('f4') / np.float32(t.dt)).astype(int)
    code = Plane().commit(hand, style, step)
    return np.column_stack([hand, code, tick]).astype('i8')

def bind(t, z, stream, tab):
    use = z['stream'] == stream
    slots = z['slot'][use].astype('i8')
    if len(np.unique(slots)) != len(slots) or np.any((slots<0)|(slots>=len(tab))):
        raise ValueError("Repeated or invalid teacher index")
    j = torch.as_tensor(slots,device=t.q_family.device)
    row = t.causal.rows[j] if stream else j
    raw = np.asarray(t.causal.raw_rows if stream else t.raw_bank_rows)[slots]
    lead = t.causal.start[j] if stream else t.q_lead[j]
    center = t.v12_sampler.center[j] if stream else torch.full_like(lead,-.34)
    values = dict(raw=raw, row=row, goal=t.q_pos[row], vel=t.q_vel[row], lead=lead,
                  center=center, code=tab[slots,1], ticks=tab[slots,2])
    for k, val in values.items():
        if torch.is_tensor(val):
            val = val.cpu().numpy()
        if not np.array_equal(val, z[k][use]):
            raise ValueError(f"B {stream=} {k} mismatched {np.count_nonzero(val != z[k][use])}")
    keys = np.zeros(len(tab)+1, np.int64)
    keys[slots] = 1 + np.flatnonzero(use)
    return keys

def attach(t):
    if (not t.right_enabled or t.dt != .02 or not t.cfg.reachable or t.motor_count != 8
            or t.cfg.v13_b_sha256 != DIGEST or t.cfg.planner_replay_split not in ("train","heldout")):
        raise ValueError("Wrong B clock, build, receiver or split")
    t.b_eval = t.cfg.planner_replay_split == 'heldout'
    dev = t.q_family.device
    def tensor(a):
        return torch.as_tensor(a,device=dev)
    t.b_leads = t.q_lead.clone()
    rules = ft48_right.public_rules(vars(t.cfg))
    if not t.b_eval:
        m = verify(t.cfg)
        with np.load(ROOT/'index.npz',allow_pickle=False) as src:
            z = dict(src)
        if len(z['slot']) != m['n'] or not np.all(np.isin(z['code'],[1,2,3,4,5,6,8])):
            raise ValueError("Invalid B labels")
        if not np.array_equal(z["offset"],np.cumsum(z["ticks"]+50,dtype=np.int64)-50):
            raise ValueError("Invalid B offsets")
        if (z['offset'][-1]+50 != m['swing'] or z['body'].max()>=m['body']
                or z['tail'].max()>=m['tail'] or z['body'].min()<0 or z['tail'].min()<0):
            raise ValueError("Invalid B addresses")
        def table(name,*shape):
            return tensor(np.memmap(ROOT/(name+".f32"),mode="c",dtype=np.float32,shape=shape))
        t.b_body = table("body",m["body"],140,55)
        if getattr(t.cfg, "v13_c_sha256", "") and dev.type == "cuda":
            from .ft48_host_table import mapped_swing
            t._b_swing_host, t.b_swing = mapped_swing(ROOT/"swing.f32", m["swing"], dev)
        else:
            t.b_swing = table("swing",m["swing"],20)
        t.b_tail = table("end",m["tail"],30,20)
        t.b_order = tensor(np.argsort(np.r_[z['rest'],z['cols']]))
        t.b_index = tensor(np.column_stack([z[k] for k in ('body','tail','offset')]).astype('i8'))
    for stream,name in [(False,'fixed'),(True,'stream')]:
        tab = routes(t,stream,rules)
        keys = np.zeros(len(tab)+1,np.int64) if t.b_eval else bind(t,z,stream,tab)
        setattr(t,'b_'+name,tensor(np.column_stack([np.vstack([tab,[0,0,-1]]),keys])))
    t.b_enabled = True
    print("B",route_name(vars(t.cfg)),"public only" if t.b_eval else f"{m['n']} exact teachers",flush=True)

def decision(t,public):
    stream = t.causal_active
    state = torch.where(stream[:,None],t.b_stream[t.causal_id],t.b_fixed[t.row.clamp_max(t.professor_count)])
    hand,code,tick,key = state.unbind(1)
    native = (t.causal_pose == 0) & (t.notice == t.causal.start[t.causal_id])
    fixed = t.shadow_ready & (t.row < t.professor_count) & (t.notice == t.b_leads[t.row])
    enabled = t.right_fresh & (t.hold == 0) & torch.where(stream,native,fixed)
    seen = enabled & (~stream | ((public[:,9] > 0) & (public[:,8] != 0))) & (hand > 0)
    locked = seen & (~stream | (public[:,10] > 0))
    # Before commitment only the sign computed from the first hand packet is public.
    pending = seen & ~locked
    final = locked & (code > 0)
    teach = final & (key > 0) & (t.k >= 60 - tick) & (t.k < 139)
    return hand,code,key,tick,pending,final,teach

def gather(t,key,k,tick):
    # A clamped, dummy gather for non-teacher rows keeps CUDA graph shapes static.
    body,tail,offset = t.b_index[(key-1).clamp_min(0)].unbind(1)
    frame = k.clamp(0,139)
    j = (offset + torch.maximum(frame.clamp_max(109)-60,-tick)).clamp(0,len(t.b_swing)-1)
    arm = torch.where((frame < 110)[:,None],t.b_swing[j],t.b_tail[tail,(frame-110).clamp(0,29)])
    return torch.cat([t.b_body[body,frame],arm],1)[:,t.b_order]

def reference(t,public,ref,true):
    hand,code,key,tick,pending,final,teach = decision(t,public)
    frame = (60-torch.round((true+public[:,6])/t.dt)).long().clamp(0,139)
    prep = t.side_ready[(hand%2==0).long(),frame]
    out = torch.where(pending[:,None],prep,ref)
    out = torch.where(final[:,None],t.hold_ref[None],out)
    if not t.b_eval:
        out = torch.where(teach[:,None],gather(t,key,t.k,tick),out)
    return out

def overlay(t,public,tape):
    hand,code,key,tick,pending,final,teach = decision(t,public)
    positive = hand%2 == 1
    signal = torch.where(final,code.float(),torch.where(positive,-7.,-8.))
    gate = pending | final
    tape['hand_locked'] = torch.where(gate,signal,tape['hand_locked'])
    tape['family'] = torch.where(final,(code-1).float(),tape['family'])
    for field in ('sign','public_face_sign'):
        tape[field] = torch.where(gate,torch.where(positive,1.,-1.),tape[field])
    tape['stroke_reference'] = torch.where(gate,teach.float(),tape['stroke_reference'])
