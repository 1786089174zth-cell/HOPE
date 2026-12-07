"""Fit additional references to immutable native FT48 returns using the pinned NoHOPE mesh verifier.

Usage: python tools/real/fit_stream_teachers.py /path/to/nohope-at-e5e55fa
The seven right-arm joints and a bounded waist preparation can adapt. Only exact-row
solutions passing the source solver's swept mesh, clearance and legal return checks are saved.
"""
import argparse
import multiprocessing
from pathlib import Path

import numpy as np

import build_mixed_six as builder
from build_mixed_six import six

WAIST = [2, 5, 8]


def setup(checkout, families):
    builder.setup_solver(checkout)
    global variants
    import build_planner_six as upstream
    variants = {}
    for f in families:
        original = builder.fits[f]
        choices = [(0., 0., 0.), (0., 0., .18), (0., -.09, .25), (-.18, -.08, .23)]
        if f == 0:
            choices += [(.18, .12, -.12), (.28, .18, -.18), (-.18, .16, -.12),
                        (.30, -.10, .10), (.0, .25, .0)]
        variants[f] = []
        for waist in choices:
            upstream.ASSETS = six.BASE if f == 0 else six.ASSETS
            fit = upstream.Fit(f, original.anchors, original.initial, (original.trace.model, original.trace.data))
            waist = np.array(waist)
            q = fit.trace.clip["joint_pos"]
            v = fit.trace.clip["joint_vel"]
            a, _, da, _ = fit.trace.weights
            q[:, WAIST] += a * waist
            v[:, WAIST] += da * waist
            if (q[:, WAIST] < upstream.a3.QDES_LO[WAIST]).any() or (q[:, WAIST] > upstream.a3.QDES_HI[WAIST]).any():
                continue
            frame = upstream.STRIKE_FRAME
            fit.q[WAIST], fit.v[WAIST] = q[frame, WAIST], v[frame, WAIST]
            fit.base[fit.idx["qpos"][WAIST]] = fit.q[WAIST]
            fit.speed[fit.idx["dof"][WAIST]] = fit.v[WAIST]
            variants[f].append((waist, fit))


def solve(job):
    row, f, point, cmd, vin, spin = job
    offsets = ((0., 0.), (.04, .12), (.055, .0))
    if f == 0:
        # A high ball can meet the upper half of the blade. The same mesh,
        # joint limits, first-contact and landing checks still apply.
        offsets = ((0., 0.), (-.04, 0.), (-.055, .04), (-.06, -.04), (.04, .12))
    for waist, fit in variants[f]:
        for offset, lift in offsets:
            solution = fit.fit(point, cmd, vin, spin, offset, lift, arm_limit=1.20)
            # The fixed-HOME table centre is y=-0.34 in the training/scoring frame.
            if solution is not None and abs(solution[7][1] + .34) < .7325:
                return (row, f, solution[1], solution[2], waist, solution[6], solution[7], solution[8])
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("nohope", type=Path)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--high-forehands", type=Path, metavar="CANDIDATES",
                   help="Fit training-only standing forehands in the high central band for independent certification")
    args = p.parse_args()
    if args.high_forehands:
        bank, adapter, rows, taught, n_static, _ = six.load_bank("train", revised=True)
        points, cmd = bank["target_position_offset"], bank["target_velocity"]
        family = adapter["family"]
        high = (family == 0) & ~taught & (abs(points[:, 0] - .58) < .0001)
        high &= (points[:, 2] >= 1.) & (points[:, 2] <= 1.13)
        # Stratify the training region by lateral position, height and source. Each
        # fit keeps the row's requested velocity, incoming ball, spin and original clock.
        rng = np.random.default_rng(17)
        indices = np.arange(len(rows))
        selected = []
        for lower_y, upper_y in zip((-.44, -.3825, -.325), (-.3825, -.325, -.275)):
            for low_z, high_z in ((1., 1.065), (1.065, 1.131)):
                for static in (True, False):
                    pool = np.flatnonzero(high & (points[:, 1] > lower_y) & (points[:, 1] <= upper_y)
                                          & (points[:, 2] >= low_z) & (points[:, 2] < high_z)
                                          & ((indices < n_static) == static))
                    selected.extend(rng.choice(pool, min(64, len(pool)), replace=False))
        jobs = [(rows[i], family[i], points[i], cmd[i], bank["incoming_velocity"][i], bank["incoming_spin"][i])
                for i in selected]
        families, output = (0,), args.high_forehands
    else:
        with np.load(six.FT48) as ft, six.flight_archive("train") as bank:
            offset = len(ft["qualified"])
            rows = bank["rows"].astype(np.int64) + offset
            truth, incoming, cmd = (bank[k].astype(float) for k in ("truth", "incoming", "target_velocity"))
            points = np.column_stack((np.full(len(rows), .58), truth[:, 2] + .4225, truth[:, 3] + .76))
            family = six.styles(points[:, 1])
            ix = np.flatnonzero(bank["match"] & np.isin(family, [2, 4]))
            jobs = [(rows[i], family[i], points[i], cmd[i], incoming[i, :3], incoming[i, 3:]) for i in ix]
        families, output = (2, 4), six.ASSETS / "stream_teachers_v2.npz"
    pairs = []
    with multiprocessing.Pool(args.workers, initializer=setup, initargs=(args.nohope, families)) as pool:
        for i, result in enumerate(pool.imap_unordered(solve, jobs, chunksize=2), 1):
            if result is not None:
                pairs.append(result)
            if i % 100 == 0:
                print(i, '/', len(jobs), 'certified', len(pairs), flush=True)
    pairs.sort(key=lambda item: item[0])
    keys = ("raw", "family", "delta_q", "delta_dq", "waist", "net_clearance", "landing_xy", "clearance")
    fields = dict(zip(keys, (np.asarray(v) for v in zip(*pairs))))
    if set(fields.get("family", [])) != set(families):
        raise ValueError("Missing a fitted forehand family")
    np.savez_compressed(output, **fields)
    print('certified by family', np.bincount(fields["family"], minlength=6).tolist(), flush=True)


if __name__ == "__main__":
    main()
