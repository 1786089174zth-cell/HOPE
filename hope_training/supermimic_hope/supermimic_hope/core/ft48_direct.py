"""Optional FT48 137k teacher trajectories. Never used as policy inputs."""
import torch


def curve(label, remaining, rest, lo, hi):
    """The 10 FT48 direct joints, in order waist + right arm.

    label holds absolute strike pose, velocity, duration and shoulder front load.
    Supports [B,22] online or [B,1,22] offline. See FT48 137k _direct.
    """
    target, vel, duration, front = label.split((10,10,1,1),dim=-1)
    t=remaining[...,None]
    pre=t>0
    span=torch.where(pre,duration.clamp_min(.02),.60)
    s=(1-t/span).clamp(0.,1.)
    urgent=1.5*((.4-duration)/.1).clamp(0.,1.)
    shoulder=torch.maximum(urgent,front)
    # Right shoulder roll is index 4 after the three waist joints.
    c=torch.cat((urgent.expand(*urgent.shape[:-1],4),shoulder,
                 urgent.expand(*urgent.shape[:-1],5)),dim=-1)
    u=torch.where(pre,s+c*s*(1-s).square(),-t/span).clamp(0.,1.)
    du=torch.where(pre,1+c*(1-s)*(1-3*s),1.)
    a=u*u*(3-2*u)
    b=torch.where(pre,u**3-u*u,u**3-2*u*u+u)*span
    da=torch.where(pre,6*u*(1-u),-6*u*(1-u))*du/span
    db=torch.where(pre,3*u*u-2*u,3*u*u-4*u+1)*du
    delta=target-rest
    q=rest+torch.where(pre,a,1-a)*delta+b*vel
    dq=da*delta+db*vel
    inside=((q>lo)&(q<hi))|((q==lo)&(dq>0))|((q==hi)&(dq<0))
    return q.clamp(lo,hi),torch.where(inside & (pre|(u<1)),dq,0.)


def use_direct(ref, hold, joints, lo, hi, label, tts, eligible):
    """Replace the *teacher*, never the observation, action ID or clock."""
    q,dq=curve(label,tts,hold[13+joints],lo[joints],hi[joints])
    candidate=hold[None].expand_as(ref).clone()
    candidate[:,13+joints]=q
    candidate[:,44+joints]=dq
    return torch.where(eligible[:,None],candidate,ref)


def active_mask(lab, family, original, stream, fixed, notice, public, in_hold):
    # The ingress gate has already selected a stroke. A revision, a delayed
    # fixed question, another side, or a different pose-specific style may
    # never silently inherit this row's label.
    committed=(public[:,9]>0)&(public[:,10]==family+1)&(public[:,8]==1-2*family.remainder(2))
    eligible=torch.where(stream,~fixed&committed,fixed&((notice-lab[:,20]).abs()<1e-6))
    return eligible & (lab[:,20]>0) & (family==original) & ~in_hold.bool()


def load_labels(task, digest, root=None):
    import json
    import numpy as np
    from .ft48_v13 import file_sha, validate_probes, safe_probes
    from .mixed_six import ASSETS, FT48, FT48_SHA
    root=root or ASSETS/'v13_professor'
    path=root/'index.json'
    if file_sha(path)!=digest:
        raise ValueError("Professor teacher index mismatch")
    meta=json.loads(path.read_text())
    split=task.cfg.planner_replay_split
    bank=ASSETS/'v12_bank.json'
    if (split not in ('train','heldout') or meta['schema']!=1 or meta['mode']!='professor'
            or meta['bank']!=task.cfg.v12_bank or file_sha(bank)!=meta['bank']
            or meta['seed']!='1918aab70a5a974ecd863c412e9f51270fcda0e913c7d076c22728f1211b5fbb'
            or file_sha(root/'direct_stroke_seed_59000.npz')!=meta['seed']
            or file_sha(FT48)!=FT48_SHA or task.dt!=.02):
        raise ValueError("Wrong professor seed, source, clock or split")
    shards=json.loads(bank.read_text())['files']
    if set(meta['teachers'])!=set(shards)|{'fixed-train.npz','fixed-heldout.npz'}:
        raise ValueError("Incomplete professor archive")
    keys=task.raw_bank_rows
    if not (np.diff(keys)>0).all():raise ValueError("Unsorted professor row map")
    data=np.zeros((len(keys),22),np.float32)
    family=task.q_family.cpu().numpy()
    pos=task.q_pos.cpu().numpy()
    vel=task.q_vel.cpu().numpy()
    lead=task.q_lead.cpu().numpy()
    support=task.ik_supported.cpu().numpy()
    with np.load(FT48,allow_pickle=False) as b:
        source_side=b['family']
        source_ok=b['qualified']
        source_pos=b['target_position_offset']
        source_vel=b['target_velocity']
        source_delta=b['strike_q']
        source_speed=b['strike_dq']
    joints=task.stroke_joints.cpu().numpy()
    hold=task.hold_ref.cpu().numpy()[13+joints]
    for name,sha in {**shards,'fixed-'+split+'.npz':FT48_SHA}.items():
        if file_sha(root/name)!=meta['teachers'][name]:
            raise ValueError("Wrong professor teacher checksum")
        with np.load(root/name,allow_pickle=False) as part:
            ids=part['row']
            if ids.dtype!=np.int64 or ids.ndim!=1 or str(part['source_sha256'])!=sha:
                raise ValueError("Wrong professor row metadata")
            test=(ids*2654435761%2**32)%5==0
            take=test if split=='heldout' else ~test
            fixed=name.startswith('fixed-')
            if fixed and not take.all():raise ValueError("Wrong fixed split")
            idx=np.searchsorted(keys,ids[take])
            if (np.any(idx>=len(keys)) or not np.array_equal(keys[idx],ids[take]) or
                len(np.unique(idx))!=len(idx) or (data[idx,20]!=0).any() or
                not np.array_equal(family[idx],part['family'][take]) or not support[idx].all()
                or not np.all((idx<task.professor_count)==fixed)):
                raise ValueError("Mismatched professor teachers")
            validate_probes(part['probes'],len(ids))
            validate_probes(part['edge'],len(ids))
            z=part['diagonal']
            if (z.shape!=(len(ids),2,8) or z.dtype!=np.int8 or ((z<0)|(z>6)).any()
                    or not safe_probes(z[:,0],z[:,1]).all()):
                raise ValueError('Failed diagonal contact test')
            a=part['label'][take]; src=part['source'][take]
            if (a.shape!=(len(idx),22) or a.dtype!=np.float32 or not np.isfinite(a).all() or
                    not ((a[:,20]>=.15999)&(a[:,20]<=1.0001)&(a[:,21]>=0)&(a[:,21]<=1.5)).all()
                    or np.any(src<0) or np.any(src>=len(source_ok)) or not source_ok[src].all()
                    or not np.array_equal(source_side[src],family[idx]%2)):
                raise ValueError("Invalid professor label or support")
            if fixed:
                if not (np.array_equal(src,keys[idx]) and np.array_equal(vel[idx],source_vel[src])
                        and np.array_equal(pos[idx],source_pos[src]) and np.array_equal(a[:,20],lead[idx])
                        and np.array_equal(hold+source_delta[src][:,joints],a[:,:10])
                        and np.array_equal(source_speed[src][:,joints],a[:,10:20])):
                    raise ValueError("Fixed row changed after FT48 certification")
            elif ((src*2654435761%2**32)%5==0).any():
                raise ValueError("Support row is from the held-out teacher set")
            data[idx]=a
    return torch.as_tensor(data,device=task.q_family.device)


@torch.no_grad()
def handoff_mask(task):
    """Validate the public ready-to-commit transition for each recorded pose.

    The direct curve starts at HOLD. A non-neutral pending public prep can
    make this a discontinuous rewind. Reject the whole pose/trace substitution
    in that case. Never expose this table to the actor or the sampling logic.
    """
    table = task.v12_ticks
    events = task.v12_events
    rows = task.causal.rows
    allowed = torch.zeros(table.shape[:2], dtype=torch.bool, device=table.device)
    ids = torch.where((task.professor_labels[rows,20] > 0) &
                      (rows >= task.professor_count))[0]
    strike = table.shape[2]-1
    ticks = torch.arange(strike+1, device=table.device)
    rest = task.hold_ref
    for pose in range(len(table)):
        for idx in ids.split(2048):
            if not len(idx):
                continue
            row = rows[idx]
            family = task.q_family[row]
            ev = events[table[pose,idx].long()]
            style = ev[:,:,10]
            locked = style > 0
            lead = (locked.long()*ticks).amax(1)
            good = (lead*task.dt + 1.e-6 >= task.professor_labels[row,20])
            matches = ((style == family[:,None]+1) & (ev[:,:,9]>0) &
                       (ev[:,:,8] == 1-2*family[:,None].remainder(2)))
            good &= (matches == (ticks <= lead[:,None])).all(1)
            prev = (lead+1).clamp_max(strike)
            prev_event = ev[torch.arange(len(idx), device=table.device),prev]
            frame = (strike - torch.round((prev*task.dt + prev_event[:,6])/task.dt)).long().clamp(0,strike)
            which = (prev_event[:,11].long()-1).clamp_min(0)
            ready = torch.where((prev_event[:,8]==0)[:,None],task.common_ready[frame],
                                task.side_ready[which,frame])
            pending = (prev_event[:,9]>0) & (lead<strike)
            # Conservative handoff limit in rad/20 ms, across all 31 joints.
            jump = (ready[:,13:44]-rest[13:44]).abs().amax(1)
            allowed[pose,idx] = good & (~pending | (jump <= .16))
    return allowed
