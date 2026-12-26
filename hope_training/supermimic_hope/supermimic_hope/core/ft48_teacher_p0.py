"""Private teachers and final-action sampling for standard FT48 training starts."""
import json
import numpy as np
import torch
from . import ft48_b as b, ft48_v14 as base

ROOT = b.ROOT.with_name("v14_teacher_p0")
DIGEST = "d3e0cef7af57a79cf41eea8b592464301e2cef3d2e3c0f4221c66c3b56100e09"
FILES = {"poses.f32", "index.npz", "evidence.npz"}

def verify(cfg):
    if (cfg.teacher_p0_sha256 != DIGEST or cfg.v14_sha256 != base.DIGEST or
            b.sha(ROOT / "manifest.json") != DIGEST or not cfg.professor_window_landing or
            not cfg.ft48_angle_and_action or cfg.retime_probability):
        raise ValueError("Unexpected FT48 P0 parent, split or manifest")
    meta = json.loads((ROOT / "manifest.json").read_text())
    if (meta["parent"] != base.DIGEST or meta["split"] != "train" or meta["schema"] != 2 or
            set(meta["files"]) != FILES or meta["n"] <= 0 or
            any(b.sha(ROOT / f) != h for f, h in meta["files"].items())):
        raise ValueError("Invalid P0 teacher bundle")
    return meta

def partition(pools, supported):
    """Keep the original order and row probability, explicitly separate physical-only draws."""
    available, other, address = [], [], []
    for pool in pools:
        ok = supported[pool]
        good, missing = pool[ok], pool[~ok]
        # A zero-length leg still needs a dummy gather source for static CUDA shapes.
        lut = torch.where(ok, ok.long().cumsum(0)-1, -(~ok).long().cumsum(0))
        available.append(good)
        other.append(missing)
        address.append(lut)
    return available, other, address

def original_draw(t, f, u, stream=False):
    if stream:
        g,m,index=t.stream_teacher_pools[f],t.p0_stream_other[f],t.p0_stream_lut[f]
    else:
        g,m,index=t.teacher_pools[f],t.p0_other[f],t.p0_lut[f]
    p = index[(u*len(index)).long()]
    if not len(g):
        return m[-p-1]
    if not len(m):
        return g[p]
    return torch.where(p >= 0, g[p.clamp_min(0)], m[(-p-1).clamp_min(0)])

def resolve(table, extra, high, p0):
    code, key = table[:,1], table[:,3]
    # Source IDs are private. The latest active overlay owns the reference.
    origin = (key>0).long()
    if extra is not None:
        origin = torch.where((extra>=0)&(key==0), 2, origin)
    origin = torch.where((high>=0)&(code==2)&(origin>0), 3, origin)
    origin = torch.where(p0>=0, 4, origin)
    return torch.where(code>0, origin, 0)


def validate_evidence(a, m):
    # The parent certificate is immutable. New rows have a separate, explicit envelope.
    n0 = m["sealed_rows"]
    if n0 != 30420 or not n0 < m["n"] or m["public_rules"] != b.LOW_ROUTE:
        raise ValueError("Unexpected teacher parent or route")
    prefix = a["legal"][:n0]
    if (prefix[:,0]!=1200).any() or (prefix<1176).any():
        raise ValueError("Invalid legacy teacher")
    with np.load(ROOT/"evidence.npz",allow_pickle=False) as f:
        e = dict(f)
    cols = ("idx","route","legal")
    if not all(np.array_equal(e[k],a[k][n0:]) for k in cols):
        raise ValueError("Incorrect teacher trial addresses")
    score, v, geom = e["legal"],e["dynamic"],e["margin"]
    count = len(score)
    st = a["stream"][n0:]
    if (score.shape!=(count,7) or v.shape!=(count,2,6,12) or geom.shape!=(count,6)
            or not np.array_equal(e["lags"],[0,5,25,10,15,20])
            or not np.isin(e["radius"],[40,50]).all() or not np.isin(e["kind"][:1403],[1,4,5,6]).all()
            or m.get("previous_n") != 32505
            or not np.isin(e["kind"][1403:],[7,8,9]).all()
            or (e["rounds"][1403:] < 7).any()
            or ((e["kind"]==4)&(e["radius"]!=40)).any()
            or (np.isin(e["kind"],[1,5])&(e["original_radius"]!=50)).any()
            or (e["original_radius"]<e["radius"]).any()
            or e["holdback"].shape!=(count,6)
            or np.any(np.where(e["radius"]==50,e["holdback"][:,0],e["holdback"][:,3])!=0)
            or np.any(np.where(e["radius"]==50,e["holdback"][:,1],e["holdback"][:,4])<1176)
            or np.any(np.where(e["radius"]==50,e["holdback"][:,2],e["holdback"][:,5])<1140)
            or ((e["kind"]==6)&(st|(e["route"][:,1]!=1))).any()
            or (e["rounds"]<4).any() or e["blade_intercepts"].any()
            or not np.array_equal(e["stream_checks"],np.where(st,e["route"][:,2]+1,0))
            or (e["history"]<e["route"][:,2]).any() or (e["history"]>52).any()
            or a["has"][n0:].any() or (a["stage"][n0:]!=14).any()
            or (score[:,0]<1176).any() or (score[:,1:]<1140).any()
            or not np.isfinite(geom).all() or not np.isfinite(v).all()
            or (geom[:,0]<-1e-5).any() or (geom[:,1]>16.00001).any() or (geom[:,2]<.002).any()
            or (geom[:,3]>=.055).any() or (geom[:,4]>5).any() or (geom[:,5]>.15).any()
            or (v[:,:,:,0]!=5).any() or (v[:,:,:,4]!=1).any()):
        raise ValueError("Invalid supplemental teacher evidence")

def attach(t):
    if t.b_eval or t.cfg.planner_replay_split != "train":
        return
    m = verify(t.cfg)
    dev = t.b_fixed.device
    with np.load(ROOT / "index.npz", allow_pickle=False) as f:
        a = {k:f[k] for k in f.files}
    st, slot, route, offs = a['stream'], a['slot'], a['route'], a['offset']
    n = m["n"]
    ticks = route[:,2]
    if (st.dtype != np.bool_ or st.shape != (n,) or slot.shape != (n,) or route.shape != (n,4)
            or not np.isin(route[:,1], (1,2,3,4,5,6)).all() or not np.array_equal(route[:,1]==4,a['stage']==7) or not ((ticks>=9)&(ticks<59)).all()
            or not np.array_equal(offs, np.cumsum(79+ticks)-79)
            or a['legal'].shape!=(n,7) or (a['legal']>1200).any() or not a['checked'].all()):
        raise ValueError("Wrong P0 schema, motion, ticks or evidence")
    validate_evidence(a,m)
    for stream, table, key in [(False,t.b_fixed,'fixed'),(True,t.b_stream,'stream')]:
        take = st == stream
        j = slot[take]
        if len(np.unique(j)) != len(j) or np.any((j<0)|(j>=len(table)-1)):
            raise ValueError("Invalid or duplicate P0 slots")
        ix = torch.as_tensor(j,device=dev)
        row = t.causal.rows[ix] if stream else ix
        raw = np.asarray(t.causal.raw_rows if stream else t.raw_bank_rows)
        if stream:
            vin = t.causal.incoming[ix]
            off = t.causal.contact_offset[ix]
            center = t.v12_sampler.center[ix]
            has = (table[ix,3]>0)|(t.d_offset[ix]>=0)
        else:
            vin = torch.cat([t.q_vin[row],t.q_spin[row]],1)
            off = torch.zeros_like(row,dtype=torch.float32)
            center = torch.full_like(off,-.34)
            has = table[ix,3]>0
        if not np.array_equal(raw[j],a['raw'][take]):
            raise ValueError("Raw row or data split mismatch")
        for field, actual in [('route',table[ix]),('q',t.q_pos[row]),('cmd',t.q_vel[row]),('vin',vin),
                              ('home',center),('ball_offset',off),('has',has)]:
            if not np.array_equal(actual.cpu().numpy(),a[field][take]):
                raise ValueError("P0 parent disagreement " + key + "/" + field)
        pointer = np.full(len(table),-1,np.int64)
        pointer[j] = offs[take]
        setattr(t,'p0_'+key, torch.as_tensor(pointer,device=dev))
    frames = int(offs[-1])+79
    padded = (frames+3)//4*4
    path = ROOT/'poses.f32'
    if path.stat().st_size!=padded*75*4:
        raise ValueError("Truncated P0 teacher table")
    if dev.type=='cuda':
        from .ft48_host_table import mapped_swing
        t._p0_host, view = mapped_swing(path,padded*75//20,dev)
        t.p0_ref = view.reshape(padded,75)[:frames]
    else:
        t.p0_ref = torch.from_numpy(np.memmap(path,mode='c',dtype='f4',shape=(frames,75)))
    # Resolve the route before defining teacher eligibility.
    t.p0_src_fixed = resolve(t.b_fixed,None,t.v14_fixed,t.p0_fixed)
    t.p0_src_stream = resolve(t.b_stream,t.d_offset,t.v14_stream,t.p0_stream)
    t.p0_available = t.p0_src_fixed > 0
    t.p0_stream_available = t.p0_src_stream > 0
    # Legacy family is a draw stratum only. Index teachers separately by the final action.
    t.p0_by_action = {}
    for name,route,source,slots in (
        ('fixed',t.b_fixed,t.p0_src_fixed,torch.cat(t.teacher_pools)),
        ('stream',t.b_stream,t.p0_src_stream,torch.arange(len(t.causal.rows),device=dev))):
        eligible = slots[source[slots]>0]
        by_code = {c:eligible[route[eligible,1]==c] for c in (1,2,3,4,5,6,8)}
        if sum(len(g) for g in by_code.values())!=m[name+'_coverage'] or len(eligible)!=m[name+'_coverage']:
            raise ValueError('Unexpected final teacher action or coverage '+name)
        t.p0_by_action[name] = by_code
    t.stream_teacher_pools,t.p0_stream_other,t.p0_stream_lut = partition(t.stream_teacher_pools,t.p0_stream_available)
    t.teacher_pools,t.p0_other,t.p0_lut = partition(t.teacher_pools,t.p0_available)
    if sum(map(len,t.teacher_pools))!=m["fixed_coverage"] or sum(map(len,t.p0_lut))!=m["fixed_population"]:
        raise ValueError("FT48 P0 fixed pool coverage mismatch")
    install_fixed(t)
    t._m['p0_audit'] = torch.zeros(32, device=dev)
    t.p0_stream_preferred = torch.zeros_like(t.row, dtype=torch.bool)
    t.p0_draw_code = torch.zeros_like(t.row)
    t.p0_draw_src = torch.zeros_like(t.row)
    if t.cfg.right_bh_trial:
        from .ft48_step_bh import attach as attach_bh
        attach_bh(t)
    print("P0 teacher bundle",n,"fixed references",m["fixed_coverage"],"of",m["fixed_population"],flush=True)

def drawn(t,ids,row,stream,trace):
    # Private labels on the actual sampled slot, after the last possible replacement.
    fixed=row.clamp_max(t.professor_count)
    t.p0_draw_code[ids]=torch.where(stream,t.b_stream[trace,1],t.b_fixed[fixed,1])
    source=torch.where(stream,t.p0_src_stream[trace],t.p0_src_fixed[fixed])
    if hasattr(t,"bh9_ref"):
        from .ft48_step_bh import address
        source=torch.where(address(t,stream,trace,fixed)>0,5,source)
    t.p0_draw_src[ids]=source

def apply(t, public, tape, ref):
    # Only the private trainer reference is replaced. Never route, announce or retime by question ID.
    _,code,_,tick,_,locked,_=b.decision(t,public)
    fixed_idx = t.row.clamp_max(t.professor_count)
    ptr = torch.where(t.causal_active,t.p0_stream[t.causal_id],t.p0_fixed[fixed_idx])
    gate = (locked & (t.k>=60-tick) & (t.k<139) & tape["goal_visible"].bool() &
            ~tape["in_hold"].bool() & (tape["hand_locked"]==code) & ((tape['family']+1)==code))
    selected = gate & (ptr>=0)
    addr = torch.where(selected,ptr+t.k-60,0)
    current = tape['stroke_reference']
    tape['p0_new'] = selected
    tape['p0_fill'] = selected & (current==0)
    tape['stroke_reference'] = torch.where(selected,torch.ones_like(current),current)
    # Post-overlay truth, including alternate pose / shortened-notice / handoff pathways.
    standard = gate & ~t.causal_active
    tape['p0_standard'] = standard
    out=torch.where(selected[:,None],t.p0_ref[addr],ref)
    if hasattr(t,"bh9_ref"):
        from .ft48_step_bh import overlay
        out=overlay(t,tape,out,gate,code)
    actual = tape['stroke_reference']>0
    source = torch.where(t.causal_active,t.p0_src_stream[t.causal_id],t.p0_src_fixed[fixed_idx])
    if hasattr(t,"bh9_ref"):
        source=torch.where(tape["bh9_reference"]>0,5,source)
    tape['p0_standard_stream'] = gate & t.causal_active
    tape['p0_mismatch'] = gate & ((actual!=(source>0)) | (selected!=(source==4)))
    tape['p0_motion_mismatch'] = (locked & (t.k>=60-tick) & (t.k<139) &
        tape['goal_visible'].bool() & ~tape['in_hold'].bool() & ~gate)
    # Alternate HOME, shortened-notice and handoff lanes use their own live reference.
    tape['p0_supervised'] = actual & (tape['hand_locked']>0) & (tape['hand_locked']==tape['family']+1) & ~tape['in_hold'].bool()
    return out

def record(t,tape,strike):
    fixed = ~t.causal_active
    active = strike & tape["p0_new"]
    standard = strike & (tape['p0_standard'] | tape['p0_standard_stream'])
    wrong_action = (t.p0_draw_code != tape['hand_locked']) & standard
    wrong_teacher = ((t.p0_draw_src>0) != tape['p0_supervised']) & standard
    claim = strike & t.p0_claim
    valid = (tape['p0_standard'] & tape['p0_supervised'] & (t.p0_draw_src>0)
             & (t.p0_draw_code==tape['hand_locked']) & ~tape['p0_mismatch'])
    # Only account at the actual strike. Alternate starts have separate clocks.
    live = strike & ~fixed
    main = live & tape['p0_standard_stream']
    special = live & ~main
    requested = main & t.p0_stream_preferred
    assigned = main & (t.p0_draw_src > 0)
    online_match = tape['p0_supervised'] & (tape['hand_locked'] == t.p0_draw_code) & ~tape['p0_mismatch']
    values=torch.stack((active&fixed,active&~fixed,active&fixed&tape["p0_fill"],
                        active&~fixed&tape["p0_fill"],strike&tape["p0_standard"],
                        strike&fixed&tape["p0_mismatch"],strike&fixed&(tape['stroke_reference']==0),
                        strike&~fixed&(tape['stroke_reference']==0),strike&tape['p0_standard_stream'],
                        strike&~fixed&tape['p0_mismatch'],strike&tape['p0_motion_mismatch'],wrong_action,wrong_teacher,
                        claim,claim&t.p0_refilled,claim&valid,claim&~valid,
                        strike&t.p0_diverted,strike&t.p0_physical,
                        strike&t.p0_physical&~tape['p0_supervised'],
                        strike&t.p0_diverted&~tape['p0_supervised'],
                        requested,requested&assigned,requested&~assigned,
                        assigned,assigned&online_match,assigned&~online_match,
                        main&~assigned,main&~assigned&tape['p0_supervised'],
                        special,special&tape['p0_supervised'],special&~tape['p0_supervised']))
    t._m['p0_audit'] += values.float().sum(1)

def report(t,out):
    totals=t._m['p0_audit']
    names=('fixed_selected','stream_selected','fixed_fills','stream_fills','standard_fixed',
           'fixed_flag_mismatch','fixed_no_reference','stream_no_reference','standard_stream','stream_flag_mismatch','motion_mismatch','drawn_motion_mismatch','drawn_teacher_mismatch',
           'fixed_teacher_claims','fixed_teacher_redrawn','fixed_teacher_confirmed',
           'fixed_teacher_missing','fixed_special_start','fixed_physical_draws','fixed_physical_no_ik','fixed_special_no_ik',
           'stream_preferred','stream_preferred_assigned','stream_preferred_unavailable',
           'stream_assigned','stream_confirmed','stream_assignment_mismatch',
           'stream_physical_only','stream_unexpected_reference',
           'stream_special_start','stream_special_supervised','stream_special_no_ik')
    for name,count in zip(names,totals.clone()):
        out['teacher_p0/'+name]=count
    totals.zero_()

def fixed_map(pools,route,source,pos,vin):
    """Precompute conditional draws. The old family is a sampling stratum, never evidence for IK."""
    packed=np.concatenate(pools)
    if not len(packed) or len(np.unique(packed))!=len(packed):
        raise ValueError("Fixed training slots must form a partition")
    fam=np.repeat(np.arange(len(pools)),[len(p) for p in pools])
    code=route[packed,1];tick=route[packed,2]
    if not np.isin(code,(1,2,3,4,5,6,8)).all() or (tick<=0).any():
        raise ValueError("Invalid fixed training route")
    ready=source[packed]>0
    # Keep the existing time bands in 20 ms ticks and the low/upper spatial bands.
    time=np.digitize(tick,[13,16,20])
    from .ft48_v12 import group_ids
    height=pos[packed,2]
    z=np.digitize(height,[.90,1.25,1.40])
    # Same four incoming-ball categories and same 10 x 16 cm bins as the physical draws.
    kind=group_ids(height,np.linalg.norm(vin[packed,:3],axis=1))
    yz=np.floor((pos[packed,1:3]-[-1.,.8])/[.1,.16]).astype(int)
    cell=np.unique(yz,axis=0,return_inverse=True)[1].reshape(-1)
    motor=fam*10+code
    spans=np.zeros((len(source),3),np.int64)
    spans[:,1]=1 # ineligible or streaming lanes use a safe dummy address
    pieces=[];end=0
    mt=motor*4+time
    mtg=mt*4+kind
    local=(mtg*4+z)*(cell.max()+1)+cell
    # Finer matches overwrite coarser ones only when enough teachers are available.
    levels=(motor,motor*4+kind,mt,mt*4+z,mtg,mtg*4+z,local,local*(tick.max()+1)+tick)
    for level,group in enumerate(levels):
        for label in np.unique(group[~ready]):
            same=group==label
            missing=packed[same&~ready]; candidates=packed[same&ready]
            if level and len(candidates)<len(missing):
                continue # do not concentrate a sparse sub-bin onto its few remaining teachers
            if not len(candidates):
                raise ValueError(f"No certified teacher in motion stratum {label}")
            spans[missing]=end,len(candidates),level
            pieces.append(candidates);end+=len(candidates)
    return np.concatenate(pieces) if pieces else packed[:1],spans

def install_fixed(t):
    dev=t.b_fixed.device
    # Physical training slots after train-only exclusions, with no dependency on legacy teacher flags.
    strata=[v[0].sort().values for v in t.bin_pools]
    if any(not len(v) for v in strata):
        raise ValueError('Empty physical FT48 stratum')
    population=torch.cat(strata)
    if not torch.equal(t.q_lead[population],t.b_leads[population]):
        raise ValueError("Original FT48 notice differs from the route used to certify IK")
    pool,spans=fixed_map([v.cpu().numpy() for v in strata],t.b_fixed.cpu().numpy(),
                         t.p0_src_fixed.cpu().numpy(),t.q_pos.cpu().numpy(),t.q_vin.cpu().numpy())
    t.p0_strata=strata
    t.p0_refill_rows=torch.as_tensor(pool,device=dev)
    t.p0_refill_spans=torch.as_tensor(spans,device=dev)
    t.p0_claim=torch.zeros_like(t.row,dtype=torch.bool)
    t.p0_refilled=torch.zeros_like(t.p0_claim)
    t.p0_diverted=torch.zeros_like(t.p0_claim)
    t.p0_physical=torch.zeros_like(t.p0_claim)

def conditional_fixed(t, row, random, claim):
    old=row.clamp_max(t.professor_count)
    start,n,_=t.p0_refill_spans[old].unbind(1)
    pick=start+torch.minimum((random*n).long(),n-1)
    swap=claim & ~t.p0_available[old]
    return torch.where(swap,t.p0_refill_rows[pick],row),swap

def choose_fixed(t,ids,row,stream,fixed,prefer_teacher,cell_draw,pose,fresh,mid,certified):
    # Called before the public packet, k, initial state and ball reset are constructed.
    # For a teacher offer the independent cell variate has not selected this row.
    standard=(~stream & (pose==0) & fresh & ~mid & ~certified & (fixed==t.q_lead[row]))
    claim=standard & prefer_teacher
    repaired,changed=conditional_fixed(t,row,cell_draw,claim)
    # The teacher preference is a request, not proof that a matching stream
    # teacher exists. A flight stays in its original V12 draw either way.
    if hasattr(t,'p0_stream_preferred'):
        t.p0_stream_preferred[ids] = stream & prefer_teacher
    t.p0_claim[ids]=claim
    t.p0_refilled[ids]=changed
    t.p0_diverted[ids]=~stream & ~standard
    t.p0_physical[ids]=standard & ~prefer_teacher
    # Replace the entire question, including the new row's own unmodified clock.
    return repaired,torch.where(changed,t.q_lead[repaired],fixed)
