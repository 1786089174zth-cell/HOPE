"""V14 training-only demonstrations and compatible causal stream revisions.

No inference routing by ID. Each public prediction is kept atomic. The teacher table
is private, available only after the usual B/D stroke commit, before C recovery.
"""
import json
import numpy as np
import torch
from . import ft48_b as b, ft48_d as d

ROOT = b.ROOT.with_name('v14')
DIGEST = '56754c7e7978b46b0765fa10868a3a4168ecadfedc258784d142b7124ea9e6bb'


def verify(cfg):
    if (cfg.v14_sha256 != DIGEST or cfg.v13_d_sha256 != d.DIGEST or
            not cfg.v13_mask_actor_radius or not cfg.v13_c_recovery or
            cfg.v12_home != 'mixed' or cfg.retime_probability or
            b.sha(ROOT / 'manifest.json') != DIGEST):
        raise ValueError('V14 requires the sealed masked D parent with C recovery')
    m = json.loads((ROOT / 'manifest.json').read_text())
    expected = {'stream/manifest.json', 'high/index.npz', 'high/poses.f32',
                *(f'visible/{i:03}.npz' for i in range(50))}
    if m['schema'] != 1 or m['parent'] != d.DIGEST or set(m['files']) != expected:
        raise ValueError('Unexpected V14 catalogue')
    for name, expected_hash in m['files'].items():
        if b.sha(ROOT / name) != expected_hash:
            raise ValueError('V14 checksum mismatch ' + name)
    return m


def merge(previous, rotated, freeze=.04):
    """Receiver order is reversed. Read only prior and current public packets.

    The older recipes own their notice, hand and style clocks. After commitment
    accept complete revisions on a compatible update. Never use a future packet
    to decide whether to accept a prefix. Propagate the chosen update over gaps.
    """
    if previous.shape != rotated.shape or previous.shape[-2:] != (61, 12):
        raise ValueError('Unexpected causal dimensions')
    out = previous.copy()
    for k in range(59, -1, -1):
        now, before = previous[..., k, :], previous[..., k+1, :]
        new, last = rotated[..., k, :], out[..., k+1, :]
        committed = (before[..., 10] > 0) & (now[..., 10] == before[..., 10])
        active = committed & (now[..., 9] > 0) & (before[..., 9] > 0) & (now[..., 8] != 0)
        stable = (new[..., 9] > 0) & (new[..., 8] == now[..., 8]) & (new[..., 10] == now[..., 10])
        revised = (before[..., :7] != now[..., :7]).any(-1)
        permitted = active & revised & (last[..., 6] + k*.02 >= freeze - 1e-7)
        same_solve = ((np.linalg.norm(new[..., :3]-now[..., :3], axis=-1) <= .05) &
                      (np.abs(new[..., 6]-now[..., 6]) <= .0200001) &
                      (np.abs(new[..., 6]-last[..., 6]) <= .0600001) &
                      (new[..., 6] + k*.02 > 0))
        refresh = permitted & stable & same_solve
        # If the newer prediction is incompatible, keep the original complete
        # update unless already frozen or it would break the 60 ms clock guard.
        use_old = permitted & (np.abs(now[..., 6]-last[..., 6]) <= .0600001)
        value = np.where(refresh[..., None], new[..., :8], now[..., :8])
        carry = active & ~(refresh | use_old)
        out[..., k, :8] = np.where(carry[..., None], last[..., :8], value)
    return out


def unpack(z):
    mask = np.unpackbits(z['change'], axis=-1, count=61)
    values = z['values']
    if not mask[:, :, 0].all() or mask.sum() != len(values) or not np.isfinite(values).all():
        raise ValueError('Invalid public field stream')
    return values[(mask.cumsum(dtype=np.int32)-1).reshape(mask.shape)]


def revise(t):
    if t.cfg.planner_replay_split != 'train':
        return
    if t.dt != .02:
        raise ValueError('Expected 50 Hz control')
    from .ft48_v11 import receiver
    contract = json.loads((b.ROOT.parent / 'contract_v2.json').read_text())
    freeze = receiver(contract)['freeze_s']
    if freeze != .04:
        raise ValueError('Unverified freeze window')
    rows = np.asarray(t.causal.raw_rows)
    touched = np.zeros(len(rows), bool)
    events = t.causal.pose_tables
    for i in range(50):
        with np.load(ROOT / 'visible' / f'{i:03}.npz', allow_pickle=False) as z:
            idx, raw = z['idx'], z['raw']
            if (not np.array_equal(rows[idx], raw) or len(np.unique(idx)) != len(idx) or
                    touched[idx].any() or np.any((raw*2654435761 % 2**32) % 5 == 0)):
                raise ValueError('Public stream source mismatch')
            touched[idx] = True
            slots = torch.as_tensor(idx, device=events.device)
            prior = events[:,slots].cpu().numpy().transpose(1,0,2,3)
            aligned = merge(prior, unpack(z), freeze)
            events[:,slots] = torch.as_tensor(aligned.transpose(1,0,2,3), device=events.device)
    if not np.array_equal(touched,(rows>=721201700)&(rows<721201700+50*8192)):
        raise ValueError('Incomplete simulated capture set')


def attach(t):
    if t.b_eval:
        return
    m = verify(t.cfg)
    with np.load(ROOT/'high/index.npz', allow_pickle=False) as z:
        src, slot, off, ticks = z['stream'], z['slot'], z['offset'], z['ticks']
        n = len(slot)
        if (not n or n != m['clips'] or np.any(ticks<7) or np.any(ticks>58) or
                src.dtype != np.bool_ or z['passed'].shape != (n,5) or z['guard'].shape != (n,5) or
                not np.array_equal(off,np.cumsum(79+ticks)-79) or
                np.any(z['passed']!=1200) or np.any(z['guard']!=21)):
            raise ValueError('Invalid high backhand clock or certificate')
        for use, table, name in ((src,t.b_stream,'stream'),(~src,t.b_fixed,'fixed')):
            j = slot[use]
            if len(j) != len(np.unique(j)) or np.any(j<0) or np.any(j>=len(table)-1):
                raise ValueError('Invalid V14 teacher slot')
            ix = torch.as_tensor(j,device=table.device)
            row = t.causal.rows[ix] if name=='stream' else ix
            ref = np.asarray(t.causal.raw_rows if name=='stream' else t.raw_bank_rows)
            state = table[ix].cpu().numpy()
            if (not np.array_equal(z['raw'][use],ref[j]) or np.any(state[:,1]!=2) or
                    not np.array_equal(state[:,2],ticks[use]) or
                    not np.array_equal(z['goal'][use],t.q_pos[row].cpu().numpy()) or
                    not np.array_equal(z['cmd'][use],t.q_vel[row].cpu().numpy())):
                raise ValueError('Public hand, teacher or command mismatch')
            allowed = state[:,3]>0
            if name=='stream':
                allowed |= t.d_offset[ix].cpu().numpy()>=0
            if not allowed.all():
                raise ValueError('Unexpected V14 fallback')
            lut = np.full(len(table),-1,np.int64)
            lut[j] = off[use]
            setattr(t,'v14_'+name,torch.as_tensor(lut,device=table.device))
    frames = int(off[-1])+79
    padded = ((frames+3)//4)*4
    path = ROOT/'high/poses.f32'
    if path.stat().st_size != padded*75*4:
        raise ValueError('V14 clip dimensions')
    device = t.b_stream.device
    if device.type=='cuda':
        from .ft48_host_table import mapped_swing
        t._v14_host, view = mapped_swing(path,padded*75//20,device)
        t.v14_ref = view.reshape(padded,75)[:frames]
    else:
        t.v14_ref = torch.from_numpy(np.memmap(path,mode='c',dtype='f4',shape=(frames,75)))


def reference(t, public, tape, ref):
    _,code,_,tick,_,locked,_ = b.decision(t,public)
    ptr = torch.where(t.causal_active,t.v14_stream[t.causal_id],
                      t.v14_fixed[t.row.clamp_max(t.professor_count)])
    ok = (locked & (ptr>=0) & (code==2) & (t.k>=60-tick) & (t.k<139) &
          (tape['stroke_reference']>0) & tape['goal_visible'].bool() & ~tape['in_hold'].bool())
    addr = torch.where(ok,ptr+t.k-60,0)
    return torch.where(ok[:,None],t.v14_ref[addr],ref)
