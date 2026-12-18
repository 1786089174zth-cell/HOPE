"""V13 public motion selection. Action numbers are 1..6, zero keeps the receiver."""
import json
import numpy as np
import torch

from .ft48_v13 import file_sha, latch
from .mixed_six import ASSETS, FT48_SHA

ROOT = ASSETS / 'v13_region'
ARCH = 'dual_body_mlp_causal_six_v13_region'
# Position in mm, speed in mm/s. The first kernel spans 5.5 cm laterally or
# 0.55 m/s in commanded speed. The second estimates forecast support at latch.
SCALE = np.array([6, 10, 10, 1, 1, 1])
RISK_SCALE = np.array([1, 2, 2, 1, 1, 7, 9])


def quantize(x):
    return np.rint(np.asarray(x, dtype='f4') * 1000).astype(np.int64)


def weights(points, query, scale, radius):
    # Exact integer arithmetic, including rounding, shared with pp_hand_router.hpp.
    # Compact quadratic kernel. Keep full support, not a discontinuous top-k vote.
    delta = (points[None] - query[:, None]) * scale
    r2 = radius * radius
    d2 = np.einsum('ijk,ijk->ij', delta, delta)
    rem = np.maximum(0, r2-d2)
    return (1000*rem*rem + (r2*r2)//2)//(r2*r2)


class Region:
    def __init__(self, samples, risk):
        for a, cols in [(samples, 18), (risk, 10)]:
            if a.ndim != 2 or a.shape[1] != cols or not 1 <= len(a) <= 50000 or a.dtype != np.int16:
                raise ValueError('Invalid V13 region arrays')
        self.samples = samples.astype('i8')
        self.risk = risk.astype('i8')

    def choose(self, command, lead, pose, side, radius=None):
        """Use only first public hand lock. Fixed questions have no forecast radius."""
        command = np.asarray(command)
        n = len(command)
        stream = radius is not None
        if not stream:
            radius = np.zeros(n)
        x = np.column_stack((command, lead, radius))
        if x.shape != (n, 8):
            raise ValueError('Expected X,Y,Z and three velocity components')
        finite = np.isfinite(x).all(1) & (np.abs(x) < 10.).all(1)
        a = quantize(np.where(finite[:, None], x, 0.))
        use = (finite & (side == -1) & np.isin(pose, [0, 1, 2])
               & (a[:, 0] >= 570) & (a[:, 0] <= 590) & (a[:, 1] > -340) & (a[:, 1] <= -100)
               & (a[:, 2] >= 1250) & (a[:, 2] < 1400)
               & (a[:, 6] >= np.where(pose == 2, 420, 380))
               & (a[:, 7] >= 0) & (a[:, 7] <= 200))
        out = np.zeros(n, dtype=np.int8)
        candidates = np.flatnonzero(use)
        for start in range(0, len(candidates), 96):
            jj = candidates[start:start+96]
            w = weights(self.samples[:, :6], a[jj, :6], SCALE, 550)
            m = w.sum(1)[:, None]
            values = (w @ self.samples[:, 6:]).reshape(-1, 3, 4)
            valid, accurate, gain, hand = values.transpose(2, 0, 1)
            # Stay on the original side on near ties. A backhand posture
            # costs two extra ticks plus a larger advantage to cross over.
            margin = np.array([50, 35, 100])[pose[jj], None]
            ok = ((m >= 8000) & (valid*100 >= m*90) & (accurate*2 >= m)
                  & (gain*100 >= margin*m) & (hand <= 0))
            if stream:
                w2 = weights(self.risk[:, :7], a[jj, 1:], RISK_SCALE, 600)
                mass = w2.sum(1)[:, None]
                ok &= (mass >= 8000) & (100*(w2 @ self.risk[:, 7:]) >= 95*mass)
            # Tie preference for the less loaded forehand when both score similarly.
            value = 10*gain + 3*accurate - 3*hand + m*np.array([0, 2, 0])
            best = np.where(ok, value, -10**15).argmax(1)
            out[jj] = np.where(ok.any(1), best*2 + 1, 0)
        return out

    def stream(self, poses, dt):
        for p in range(len(poses)):
            for t in poses[p].split(8192):
                idx, first, lead = latch(t.detach().cpu().numpy(), dt)
                code = self.choose(first[:, :6], lead, np.full(len(idx), p), first[:, 8], first[:, 7])
                code[idx < 0] = 0
                pick = torch.as_tensor(code, device=t.device, dtype=t.dtype)[:, None]
                active = (pick > 0) & (t[:, :, 8] != 0) & (t[:, :, 9] > 0)
                # Pending forehand, then the actual motion only at the receiver's style lock.
                for col in (8, 11):
                    t[:, :, col] = torch.where(active, 1., t[:, :, col])
                t[:, :, 10] = torch.where(active & (t[:, :, 10] > 0), pick, t[:, :, 10])


def load(digest, candidate, bank, professor, root=ROOT):
    path = root/'index.json'
    if file_sha(path) != digest:
        raise ValueError('V13 regional decision checksum')
    meta = json.loads(path.read_text())
    if (meta['schema'] != 1 or meta['candidate'] != candidate or meta['bank'] != bank
            or meta['professor'] != professor or meta['source'] != FT48_SHA
            or file_sha(root/'public.npz') != meta['public']):
        raise ValueError('V13 regional teacher / receiver mismatch')
    with np.load(root/'public.npz', allow_pickle=False) as z:
        return Region(z['samples'], z['risk']), meta


def metadata(task):
    sha = task['v13_region_sha256']
    rule, _ = load(sha, task['v13_index'], task['v12_bank'], task['v13_refit_sha256'])
    return dict(ft48_v13_region=sha, ft48_v13_index=task['v13_index'],
                ft48_v13_samples=','.join(map(str, rule.samples.ravel())),
                ft48_v13_risk=','.join(map(str, rule.risk.ravel())))



def require_all_training_pairs(choice, loc, f):
    # Check the converse of the existing row validation, on the same rounded
    # choices that the online router will actually publish for these poses.
    poses, rows = np.nonzero(choice)
    expected = np.unique(rows * 6 + choice[poses, rows].astype(np.int64) - 1)
    supplied = np.sort(loc * 6 + f)
    if not np.array_equal(supplied, expected):
        missing = np.setdiff1d(expected, supplied, assume_unique=True)
        extra = np.setdiff1d(supplied, expected, assume_unique=True)
        raise ValueError(f'V13 regional IK coverage mismatch, missing={len(missing)} extra={len(extra)}')


def attach(task, root=ROOT):
    """Cache the pure command function for all fixed rows. Row IDs are used
    only to join certified training parameters, never to select a motion.
    """
    cfg = task.cfg
    rule, meta = load(cfg.v13_region_sha256, cfg.v13_index, cfg.v12_bank,
                      cfg.v13_refit_sha256, root)
    size = task.professor_count
    device = task.q_family.device
    x = torch.cat((task.q_pos[:size], task.q_vel[:size]), 1).cpu().numpy()
    lead = task.q_lead[:size].cpu().numpy()
    side = 1 - 2*(task.q_family[:size].cpu().numpy() % 2)
    choice = np.zeros((3, len(task.q_family)), 'i1')
    for pose in range(3):
        choice[pose, :size] = rule.choose(x, lead, np.full(size, pose), side)
    task.region_codes = torch.as_tensor(choice, device=device)
    if cfg.planner_replay_split != 'train':
        return rule
    path = root/'ik-train.npz'
    if file_sha(path) != meta['ik']:
        raise ValueError('V13 regional IK checksum')
    with np.load(path, allow_pickle=False) as data:
        rows, f = data['row'], data['new']
        keys = task.raw_bank_rows[:size]
        loc = np.searchsorted(keys, rows)
        n = len(rows)
        if (not n or (loc >= size).any() or not np.array_equal(keys[loc], rows)
                or not np.isin(f, (0, 2, 4)).all() or f.dtype != np.int64
                or len(np.unique(loc*6+f)) != n or not (choice[:, loc] == f+1).any(0).all()
                or (((rows*2654435761 % 2**32) % 5) == 0).any()):
            raise ValueError('V13 regional IK split/action mismatch')
        require_all_training_pairs(choice[:, :size], loc, f)
        j = torch.as_tensor(loc, device=device)
        def same(field, expected):
            return np.array_equal(field[j].cpu().numpy(), expected)
        p, q = data['params'], data['q']
        if (not same(task.q_pos, q[:, :3]) or not same(task.q_vel, data['cmd'])
                or not same(task.q_vin, q[:, 3:6]) or not same(task.q_spin, q[:, 6:9])
                or not same(task.q_lead, data['notice']) or not same(task.q_family, data['family'])
                or not (q[:, 9] == 0).all() or not (data['probes'][:, 0] == 5).all()
                or p.shape != (n, 17) or p.dtype != np.float32 or not np.isfinite(p).all()
                or (np.abs(p[:, 10:]) > 10.00001).any()):
            raise ValueError('V13 regional teacher mismatch')
        start = len(task.teacher_params)
        task.teacher_params = torch.cat((task.teacher_params, torch.as_tensor(p, device=device)))
        task.forehand_lift = torch.cat((task.forehand_lift, task.forehand_lift.new_zeros(n)))
        pair = torch.zeros((size+1, 3), dtype=torch.long, device=device)
        pair[j, torch.as_tensor(f//2, device=device)] = torch.arange(start, start+n, device=device)
        task.region_pairs = pair
    return rule


def draw(task, row, family, stream, notice, ids, resetting):
    # New episodes have no previous arm. On a handoff classify the live posture
    # once. The rounded high forehand time budget also rejects artificial shorts.
    pose = torch.zeros_like(row)
    if not resetting:
        q = task.sim.qpos[ids[:, None], task.sim.qids[task.causal.pose_joints]]
        pose = (q[:, None]-task.causal.pose_anchors).square().sum(-1).argmin(-1)
    code = task.region_codes[pose, row].long()
    keep = stream | (notice != task.q_lead[row]) | (family != task.q_family[row]) | (code == 0)
    return torch.where(keep, family, code-1)


def verify_assets(cfg):
    """Validate the entire regional training overlay, including the held-out split."""
    from .ft48_v13 import load_index
    from .mixed_six import ASSETS
    candidates = load_index(cfg.v13_index, cfg.v12_bank)
    _, region = load(cfg.v13_region_sha256, cfg.v13_index, cfg.v12_bank, cfg.v13_refit_sha256)
    root = ASSETS / "v13_professor"
    if file_sha(root / "index.json") != cfg.v13_refit_sha256:
        raise ValueError("V13 professor index checksum")
    teacher = json.loads((root / "index.json").read_text())
    shards = set(json.loads((ASSETS / "v12_bank.json").read_text())["files"])
    if (teacher["bank"] != cfg.v12_bank or teacher["mode"] != "professor"
            or set(candidates["teachers"]) != shards
            or set(teacher["teachers"]) != shards | {"fixed-train.npz", "fixed-heldout.npz"}):
        raise ValueError("V13 overlay does not match all V12 shards")
    required = {root / k: v for k, v in teacher["teachers"].items()}
    required.update({ASSETS / "v13_candidates" / ("candidates_" + k): v
                     for k, v in candidates["teachers"].items()})
    required[root / "direct_stroke_seed_59000.npz"] = teacher["seed"]
    required[ROOT / "ik-train.npz"] = region["ik"]
    for path, digest in required.items():
        if file_sha(path) != digest:
            raise ValueError(f"V13 asset checksum mismatch: {path.name}")
