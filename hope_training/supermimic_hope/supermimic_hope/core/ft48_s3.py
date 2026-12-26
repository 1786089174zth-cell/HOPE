"""Offline seventh motion. Keep wire IDs, motion bank indices and motor codes distinct."""
import numpy as np
import torch
from .ft48_v13 import file_sha
from .mixed_six import ASSETS

PATH = ASSETS / 'v13_region' / 's3-preview.npz'
NAME = 'step_left_video_forehand'


def propose(packet, pose=0, fresh=True):
    """First public committed style only. This narrow probe is never enabled on hardware."""
    x = np.asarray(packet, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 9:
        raise ValueError('Expected xyz, command velocity, countdown, radius and hand')
    finite = np.isfinite(x).all(1) & (np.abs(x) < 10).all(1)
    b = np.rint(np.where(finite[:, None], x[:, :8], 0) * 1000).astype(np.int64)
    dp = b[:, :3] - [595, -320, 1290]
    dv = b[:, 3:6] - [2430, 370, 580]
    return (finite & (np.asarray(pose) == 0) & np.asarray(fresh, dtype=bool)
            & (np.abs(x[:, 8]) == 1) & (b[:, 6] >= 370) & (b[:, 7] >= 0)
            & (b[:, 7] <= 200) & ((dp*dp).sum(1) <= 400) & ((dv*dv).sum(1) <= 250000))


def public_inputs(t, stream):
    if not stream:
        n = t.professor_count
        q = torch.cat((t.q_pos[:n], t.q_vel[:n]), 1)
        return np.column_stack([q.numpy(), t.q_lead[:n].numpy(), np.zeros(n),
                                1-2*(t.q_family[:n].numpy() % 2)])
    data = []
    for ticks in t.v12_ticks[0].split(4096):
        events = t.v12_events[ticks.long()].numpy()
        # Reverse clock. Cache the first *visible* committed packet, never the terminal command.
        good = (events[:, :, 9] > 0) & (events[:, :, 10] > 0)
        idx = np.where(good, np.arange(events.shape[1]), -1).max(1)
        first = events[np.arange(len(idx)), idx.clip(min=0)]
        lead = idx*t.dt + first[:, 6]
        data.append(np.column_stack([first[:, :6], lead, first[:, 7], np.where(idx >= 0, first[:, 8], 0)]))
    return np.vstack(data)


def attach(t, path=PATH):
    if (t.q_family.is_cuda or not getattr(t, 'shadow_enabled', False)
            or t.cfg.planner_replay_split != 'train' or t.cfg.retime_probability or t.dt != .02):
        raise ValueError('S3 preview requires local CPU, original V13 shadow data and a 20 ms clock')
    if file_sha(path) != t.cfg.v13_s3_preview:
        raise ValueError('S3 reference checksum')
    with np.load(path, allow_pickle=False) as f:
        z = dict(f)
    if str(z['parent']) != t.cfg.v13_shadow_sha256:
        raise ValueError('Wrong parent bank')
    n = len(z['slot'])
    if (not n or z['stream'].dtype != bool or z['stream'].shape != (n,)
            or z['tr'].shape != (n, 140, 75) or z['p'].shape != (n, 17)
            or not np.isfinite(z['tr']).all() or not np.isfinite(z['p']).all()
            or not (z['nominal'] == 5).all()):
        raise ValueError('Invalid S3 reference')
    for stream in [False, True]:
        x = public_inputs(t, stream)
        chosen = np.flatnonzero(propose(x))
        keep = z['stream'] == stream
        if not np.array_equal(chosen, z['slot'][keep]):
            raise ValueError('Every selected command needs exactly one matching S3 reference')
        idx = torch.as_tensor(chosen)
        row = t.causal.rows[idx] if stream else idx
        raw = t.causal.raw_rows[chosen] if stream else t.raw_bank_rows[chosen]
        if (not np.array_equal(row.numpy(), z['row'][keep]) or not np.array_equal(raw, z['raw'][keep])
                or not np.array_equal(t.q_pos[row].numpy(), z['q'][keep, :3])
                or not np.array_equal(t.q_vel[row].numpy(), z['cmd'][keep])):
            raise ValueError('Mismatched S3 source')
        mapping = torch.zeros(len(x)+1, dtype=torch.long)
        mapping[idx] = torch.as_tensor(1+np.flatnonzero(keep))
        setattr(t, 's3_stream' if stream else 's3_fixed', mapping)
    t.s3_fresh = torch.zeros_like(t.causal_active)
    t.s3_ref = torch.cat((torch.zeros(1, 140, 75), torch.from_numpy(z['tr'])))
    start = len(t.teacher_params)
    t.s3_pair = torch.arange(start-1, start+n)
    t.s3_pair[0] = 0
    t.teacher_params = torch.cat((t.teacher_params, torch.from_numpy(z['p'])))
    t.forehand_lift = torch.cat((t.forehand_lift, t.forehand_lift.new_zeros(n)))
    t.s3_enabled = True


def active(t, public):
    stream = t.causal_active
    fixed = t.shadow_ready & (t.notice == t.q_lead[t.row])
    live = ((t.causal_pose == 0) & (t.notice == t.causal.start[t.causal_id])
            & (public[:, 9] > 0) & (public[:, 8].abs() == 1))
    key = torch.where(stream, t.s3_stream[t.causal_id], t.s3_fixed[t.row.clamp_max(t.professor_count)])
    enabled = t.s3_fresh & (t.hold == 0) & torch.where(stream, live, fixed)
    locked = enabled & (~stream | (public[:, 10] > 0))
    return torch.where(locked, key, 0)


def overlay(t, public, tape):
    # Teacher parameters and qpos are private supervision. Only the public
    # style channel changes in the actor frame. Never alter wire acceptance.
    i = active(t, public)
    valid = i > 0
    use = valid & ~tape['in_hold'].bool()
    tape['ref'] = torch.where(use[:, None], t.s3_ref[i, t.k.clamp(0, 139)], tape['ref'])
    tape['hand_locked'] = torch.where(valid, 7., tape['hand_locked'])
    tape['family'] = torch.where(valid, 6., tape['family'])
    for field in ('sign', 'public_face_sign'):
        tape[field] = torch.where(valid, 1., tape[field])
    tape['stroke_reference'] = torch.where(use, 1., torch.where(valid, 0., tape['stroke_reference']))
