"""Training-only additional public flight replays, bounded sampler and verified IK clips.
The B receiver alone chooses the hand/action. No look-ahead, new actor features or RNG.
"""
import json
import numpy as np
import torch
from . import ft48_b as b, ft48_c as c, ft48_v12 as base

ROOT = b.ROOT.with_name('v13_d')
DIGEST = 'eb96c2febaa7566f3f0f13ae494fcbda16e2064a6243ff5a874968b7046991fb'
CELL_CAP = 3.98   # leave room for float32 CDF rounding below 4x conditional uniform
NATURAL = .35
ORIGINAL = 302069


def stream_root(cfg):
    if getattr(cfg, "v14_sha256", ""):
        from .ft48_v14 import ROOT as candidate
        return candidate / "stream"
    return ROOT


def verify(cfg):
    if (cfg.v13_d_sha256 != DIGEST or cfg.v13_c_sha256 != c.DIGEST
            or cfg.v13_b_sha256 != b.DIGEST or not cfg.v13_c_recovery
            or not cfg.v13_mask_actor_radius or cfg.v12_home != 'mixed'
            or cfg.causal_stream_probability != .5 or cfg.retime_probability):
        raise ValueError('D requires the approved mixed HOME C-rally parent')
    root = stream_root(cfg)
    expected = DIGEST
    if getattr(cfg, "v14_sha256", ""):
        from .ft48_v14 import verify as verify_v14
        expected = verify_v14(cfg)['files']['stream/manifest.json']
    if b.sha(root/'manifest.json') != expected:
        raise ValueError('D manifest mismatch')
    m = json.loads((root/'manifest.json').read_text())
    if (m['schema'] != 1 or m['parent'] != c.DIGEST or m['bank'] != cfg.v12_bank
            or m['original'] != ORIGINAL or set(m['files']) != {'launches.npz','poses.f32','index.npz'}
            or m['cell_cap'] != CELL_CAP or m['natural'] != NATURAL):
        raise ValueError('Invalid D parent or sampling configuration')
    for name, digest in m['files'].items():
        if b.sha(root/name) != digest:
            raise ValueError('Changed D file ' + name)
    return m


def extend(flights, cfg):
    if flights.split != 'train':
        return
    m = verify(cfg)
    with np.load(stream_root(cfg)/'launches.npz', allow_pickle=False) as f:
        add = dict(f)
    rows = add['row']
    n = len(rows)
    ok = np.isfinite(add['parameters']).all(2)
    if (set(add) != set(flights.data) or n != m['new'] or n == 0
            or np.unique(rows).size != n or not np.array_equal(rows, add['parent'])
            or ((rows * 2654435761 % 2**32) % 5 == 0).any()
            or rows.min() <= flights.data['row'].max() or not (np.diff(rows)>0).all()
            or not np.isin(add['center'],np.array([0,-.34],'f')).all()
            or not np.isfinite(add['tables']).all()
            or not np.array_equal(add['tables'][:,:,0,10],add['codes']+1)
            or not ok[np.arange(n)[:,None], add['codes']].all()):
        raise ValueError('Unexpected D split, launch or public replay')
    for k,a in add.items():
        x = flights.data[k]
        if x.dtype != a.dtype or x.shape[1:] != a.shape[1:]:
            raise ValueError('D replay schema mismatch ' + k)
        flights.data[k] = np.concatenate((x,a))
    flights.available = np.concatenate((flights.available,ok))


def allocate(length, requested):
    """Preserve nonempty notice/source strata. Return excess by number of rows."""
    x = np.asarray(length, dtype=np.float64)
    y = np.asarray(requested, dtype=np.float64)
    if x.shape != y.shape or not len(x) or not np.all((x>0)&(y>0)):
        raise ValueError('Expected non-empty positive cells')
    u = x / x.sum()
    q = (1-NATURAL)*(y/y.sum()) + NATURAL*u
    limit = CELL_CAP*u
    q = np.minimum(q,limit)
    for _ in range(len(q)+1):
        missing = 1 - q.sum()
        if missing <= 1.e-14:
            break
        share = u * (q < limit)
        q = np.minimum(limit, q + missing * (share/share.sum()))
    if abs(q.sum()-1) > 1e-12 or (q <= 0).any() or (q > limit + 1e-14).any():
        raise ValueError('Invalid bounded distribution')
    return q


def rebalance(s, raw):
    # Freeze membership, ordering, source split and the two-uniform draw API.
    idx = s.indices.cpu().numpy()
    begin = s.begin.cpu().numpy()
    lengths = s.count.cpu().numpy()
    g = s.group.cpu().numpy()
    if not np.array_equal(np.sort(idx),np.arange(len(raw))):
        raise ValueError('Mixed HOME must cover every slot exactly once')
    cells = g[idx[begin]]
    if not np.array_equal(np.repeat(cells,lengths),g[idx]):
        raise ValueError('Cell spanning multiple physical flight groups')
    _,inverse = np.unique(raw,return_inverse=True)
    stages = []
    for old, mix in zip(s.stages, base.WEIGHTS, strict=True):
        desired = np.diff(np.r_[0.,old.cpu().numpy().astype('d'),1.])
        pm = np.zeros_like(desired)
        for k, target in enumerate(mix):
            sel = cells == k
            pm[sel] = target * allocate(lengths[sel],desired[sel])
        cdf = pm.cumsum()[:-1].astype('f4')
        actual = np.diff(np.r_[0.,cdf.astype('d'),1.])
        rate = np.zeros(len(raw))
        rate[idx] = np.repeat(actual/lengths,lengths)
        physical = np.bincount(inverse,weights=rate)[inverse]
        ratios = physical*np.bincount(g)[g]/np.asarray(mix)[g]
        if ((rate <= 0).any() or ratios.max()>4.0
                or not np.allclose(np.bincount(g,weights=rate),mix,atol=1e-7,rtol=0)):
            raise ValueError('D probability cap, coverage or group mix failed')
        stages.append(torch.as_tensor(cdf,device=s.indices.device))
    s.stages = stages
    s.update(0)


def attach(t):
    if t.b_eval:
        return
    if t.dt != .02 or t.c_preparation is None or t.c_recovery is None:
        raise ValueError('D teacher clock or recovery mismatch')
    with np.load(stream_root(t.cfg)/'index.npz',allow_pickle=False) as f:
        z = dict(f)
    slot, offset = z['slot'], z['offset']
    n = len(t.causal.raw_rows)
    dev = t.q_family.device
    route = t.b_stream[:-1].cpu().numpy()
    rows = t.causal.rows.cpu().numpy()[slot]
    ticks = route[slot,2]
    if (not np.array_equal(np.unique(slot),slot) or slot.min()<0 or slot.max()>=n
            or not np.array_equal(slot[slot>=ORIGINAL],np.arange(ORIGINAL,n))
            or np.any(route[slot,3] != 0) or not np.array_equal(route[slot,:3],z['route'])
            or np.any(ticks<7) or np.any(ticks>=59)
            or not np.isin(route[slot,1],np.arange(1,7)).all()
            or not np.array_equal(offset,np.cumsum(79+ticks)-79)
            or not np.array_equal(z['raw'],t.causal.raw_rows[slot])
            or not np.array_equal(z['center'],t.v12_sampler.center[slot].cpu().numpy())
            or not np.array_equal(z['cmd'],t.q_vel[rows].cpu().numpy())
            or not np.array_equal(z['pos'],t.q_pos[rows].cpu().numpy())
            or not np.array_equal(z['incoming'],t.causal.incoming[slot].cpu().numpy())
            or not np.array_equal(z['lead'],t.causal.notice_lead[slot].cpu().numpy())
            or not np.array_equal(z['contact_offset'],t.causal.contact_offset[slot].cpu().numpy())):
        raise ValueError('D teacher assignment, timing or physical target mismatch')
    frames = int(offset[-1])+79
    padded = ((frames+3)//4)*4
    path = stream_root(t.cfg)/'poses.f32'
    if path.stat().st_size != padded * 75 * 4:
        raise ValueError('D pose table size')
    if dev.type == 'cuda':
        from .ft48_host_table import mapped_swing
        t._d_host, view = mapped_swing(path,padded*75//20,dev)
        t.d_ref = view.reshape(padded,75)[:frames]
    else:
        t.d_ref = torch.from_numpy(np.memmap(path,mode='c',dtype='f4',shape=(frames,75)))
    keys = np.full(n+1,-1,np.int64)
    keys[slot] = offset
    t.d_offset = torch.as_tensor(keys,device=dev)
    print('V13 D',n,'streaming slots,',len(slot),'extra teachers, mixed HOME, capped',flush=True)


def overlay(t,public,tape):
    # A teacher can contribute only after the actual public stroke lock.
    _,_,key,tick,_,locked,_ = b.decision(t,public)
    off = t.d_offset[t.causal_id]
    use = (t.causal_active & locked & (key==0) & (off>=0) &
           (t.k>=60-tick) & (t.k<139) & tape['goal_visible'].bool() & ~tape['in_hold'].bool())
    # Inactive lanes share a single dummy row even under graph capture.
    adr = torch.where(use,off+t.k-60,0)
    tape['ref'] = torch.where(use[:,None],t.d_ref[adr],tape['ref'])
    tape['stroke_reference'] = torch.where(use,1.,tape['stroke_reference'])
