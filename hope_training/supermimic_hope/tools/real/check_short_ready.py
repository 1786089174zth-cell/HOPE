"""Select paired short-notice TRAIN references without changing the final 100 ms."""
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicHermiteSpline

from refine_reachable import audit, track, K, J


def shortened(c, states, ticks):
    w, dw = audit.six.short_ready_weight(-c.tensor(ticks)*c.dt)
    out = states.clone()
    rest = c.task.hold_ref[13+J]
    delta = states[:, :, 13+J] - rest
    out[:, :, 13+J] = rest + w[:, None]*delta
    out[:, :, 44+J] = w[:, None]*states[:, :, 44+J] + dw[:, None]*delta
    out[:, ticks >= -5] = states[:, ticks >= -5]
    return out


def safe(c, f, params):
    # The joint path and the adapter are affine. Rebuild the same 10 ms
    # Hermite grid used by Clocks for both the base pose and the two weights.
    ticks = np.arange(-19, -4)
    base = shortened(c, c.state[f, K+ticks][None], ticks)[0]
    w, dw = audit.six.short_ready_weight(-c.tensor(ticks)*c.dt)
    a = c.weights[f][K+ticks].clone()
    a[:, 2:] = w[:, None]*a[:, 2:] + dw[:, None]*a[:, :2]
    a[:, :2] *= w[:, None]
    a[-1] = c.weights[f][K-5]
    curve = CubicHermiteSpline(ticks*c.dt, np.c_[base[:, 13+J], a[:, :2]],
                               np.c_[base[:, 44+J], a[:, 2:]], axis=0)
    marks = np.arange(-38, -9)*c.dt/2
    grid = c.whole_grids[f][2*K-38:2*K-9].copy()
    grid[:, np.r_[7+J, 38, 39]] = curve(marks)
    result = []
    for start in range(0, len(params), 512):
        batch = params[start:start+512]
        def correct(x):
            return x[:, :10] + x[:, 10, None]*batch[:, None, :10] + x[:, 11, None]*np.pad(
                batch[:, None, 10:], ((0, 0), (0, 0), (3, 0)))
        q, v = correct(curve(marks)), correct(curve(marks, 1))
        valid = ((q >= c.lo.numpy()-1e-5) & (q <= c.hi.numpy()+1e-5) & (abs(v) <= 16.00001)).all((1, 2))
        result.append(valid & c.native.clear(grid, batch).astype(bool))
    return np.concatenate(result)


@torch.inference_mode()
def check(recipe, native, out, threads):
    torch.manual_seed(17)
    c = audit.Clocks(recipe, native, threads, cpu=True)
    t = c.task
    assert t.cfg.refined_ik_sha256 and t.cfg.planner_replay_split == "train"
    rng = np.random.default_rng(17)
    tests = []
    for f in range(2):
        ids = rng.permutation(t.teacher_pools[f].numpy())[:1024]
        params = t.teacher_params[t.teacher_pairs[ids, f].long()].numpy()
        ok = safe(c, f, params)
        print("stroke, sample, limit/clearance passed", f+1, len(ids), ok.sum(), flush=True)
        for start in range(0, len(ids), 64):
            i = np.flatnonzero(ok[start:start+64]) + start
            if not len(i):
                continue
            rows = ids[i]
            ticks = np.arange(-16, 1)
            full = c.adapted(f, params[i], K+ticks)
            short = shortened(c, full, ticks)
            torch.testing.assert_close(full[:, -6:], short[:, -6:], rtol=0, atol=0)
            for n in (8, 11, 14, 17):
                a, b = [track(c, f, v[:, -n:], t.q_pos[rows].numpy(), t.q_vel[rows].numpy())
                        for v in (full, short)]
                good = ((b[:, 0] <= a[:, 0]+.25) & (b[:, 1] <= a[:, 1]) & (b[:, 2] <= a[:, 2]+.02)
                        & (b[:, 4] <= a[:, 4]) & (b[:, 5] <= a[:, 5]*1.02) & (b[:, 6] >= a[:, 6]-.005))
                tests.extend([[t.raw_bank_rows[row], f, n, good[k], *a[k], *b[k]] for k, row in enumerate(rows)])
    data = np.array(tests)
    np.save(out/"short_pd.npy", data)
    keep = data[data[:, 3] > 0, :3].astype("i8")
    print("retained by family", np.bincount(keep[:, 1]))
    if len(np.unique(keep[:, 1])) != 2:
        raise ValueError("Missing verified short stroke")
    audit.atomic_npz(out/"reachable_short.npz", ik=np.array(t.cfg.refined_ik_sha256), keys=keep)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build = args.out.resolve()/"build"
    build.mkdir(parents=True, exist_ok=True)
    check(args.recipe, audit.compile_native(build), args.out, 6)
