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


def setup(checkout):
    builder.setup_solver(checkout)
    global variants
    import build_planner_six as upstream
    variants = {}
    for f in (2, 4):
        original = builder.fits[f]
        choices = [(0., 0., 0.), (0., 0., .18), (0., -.09, .25), (-.18, -.08, .23)]
        variants[f] = []
        for waist in choices:
            upstream.ASSETS = six.ASSETS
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
    for waist, fit in variants[f]:
        for offset, lift in ((0., 0.), (.04, .12), (.055, .0)):
            solution = fit.fit(point, cmd, vin, spin, offset, lift, arm_limit=1.20)
            # The fixed-HOME table centre is y=-0.34 in the training/scoring frame.
            if solution is not None and abs(solution[7][1] + .34) < .7325:
                return (row, f, solution[1], solution[2], waist, solution[6], solution[7], solution[8])
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("nohope", type=Path)
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    with np.load(six.FT48) as ft, six.flight_archive("train") as bank:
        offset = len(ft["qualified"])
        rows = bank["rows"].astype(np.int64) + offset
        truth, incoming, cmd = (bank[k].astype(float) for k in ("truth", "incoming", "target_velocity"))
        points = np.column_stack((np.full(len(rows), .58), truth[:, 2] + .4225, truth[:, 3] + .76))
        family = six.styles(points[:, 1])
        ix = np.flatnonzero(bank["match"] & np.isin(family, [2, 4]))
        jobs = [(rows[i], family[i], points[i], cmd[i], incoming[i, :3], incoming[i, 3:]) for i in ix]
    pairs = []
    with multiprocessing.Pool(args.workers, initializer=setup, initargs=(args.nohope,)) as pool:
        for i, result in enumerate(pool.imap_unordered(solve, jobs, chunksize=2), 1):
            if result is not None:
                pairs.append(result)
            if i % 100 == 0:
                print(i, '/', len(jobs), 'certified', len(pairs), flush=True)
    pairs.sort(key=lambda item: item[0])
    keys = ("raw", "family", "delta_q", "delta_dq", "waist", "net_clearance", "landing_xy", "clearance")
    fields = dict(zip(keys, (np.asarray(v) for v in zip(*pairs))))
    if set(fields.get("family", [])) != {2, 4}:
        raise ValueError("Both new forehands need verified native-flight examples")
    np.savez_compressed(six.ASSETS / "stream_teachers_v2.npz", **fields)
    print('certified by family', np.bincount(fields["family"], minlength=6).tolist(), flush=True)


if __name__ == "__main__":
    main()
