"""Fit missing v6 training pairs with the existing mesh, joint, velocity and clearance tests."""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import verify_six_bank as audit
from supermimic_hope.core import verified_strokes as vs


def solve(config, out, native, threads):
    six = audit.six
    c = audit.Clocks(config, native, threads, cpu=True)
    bank, _, rows, _, fixed, _ = six.load_bank("train", revised=True, early_prepare=True)
    eligible, _ = six.ik_eligibility("train", rows)
    pairs, params = vs.teacher_arrays("train", rows, eligible)
    pos, vel = bank["target_position_offset"], bank["target_velocity"]
    family = vs.StrokeSelector(six.sha(vs.ADAPTIVE_TREE)).predict(np.column_stack((pos[:, 1:], vel)))
    need = eligible & (pairs[np.arange(len(rows)), family] == 0)
    # Continuous flights need the measured sub-tick contact offset; never substitute zero.
    questions, _ = audit.load_questions()
    np.testing.assert_array_equal(rows, questions["row"][:len(rows)])
    features = audit.features(pos, vel)
    result = np.full((len(rows), 17), np.nan, "f4")
    stage = np.zeros(len(rows), "i1")
    for f in range(6):
        pool = np.flatnonzero(pairs[:, f])
        wanted = np.flatnonzero(need & (family == f))
        if not len(wanted):
            continue
        tree = cKDTree(features[pool])
        sign = 1 if f % 2 == 0 else -1
        base = c.base[f, audit.STRIKE_FRAME]
        joints = base[13+audit.ADAPTED]
        lo = np.maximum(-audit.CAP, np.asarray(audit.a3.QDES_LO)[audit.ADAPTED]-joints)
        hi = np.minimum(audit.CAP, np.asarray(audit.a3.QDES_HI)[audit.ADAPTED]-joints)
        for patch, lift, rank in [(0., 0., 0), (.035, .04, 1), (-.035, .04, 1), (0., .08, 2)]:
            remaining = wanted[stage[wanted] != audit.PASS]
            for start in range(0, len(remaining), 384):
                ix = remaining[start:start+384]
                seeds = pool[tree.query(features[ix], k=3)[1][:, rank]]
                guess = params[pairs[seeds, f], :10]
                x = c.native.fit(base, pos[ix], vel[ix], guess, np.stack((lo, hi)), sign, patch, lift)
                trial = x[:, :17].astype("f4")
                q = questions["question"][ix]
                pose, speed = c.exact_pose(f, trial, q, vel[ix])
                passed, _ = c.grade(f, trial, q, vel[ix], bank["time_to_strike"][ix],
                                    pose & (x[:, 17] <= .048) & (x[:, 18] >= .98), speed & (x[:, 19] <= .32))
                stage[ix] = np.maximum(stage[ix], passed)
                result[ix[passed == audit.PASS]] = trial[passed == audit.PASS]
        print("stroke", f+1, "attempts", len(wanted), "verified", sum(stage[wanted] == audit.PASS), flush=True)
    ok = stage == audit.PASS
    audit.atomic_npz(out / "refit-audit.npz", raw=rows[need], family=family[need], stage=stage[need])
    audit.atomic_npz(out / "adaptive_teachers.npz", raw=rows[ok], family=family[ok], params=result[ok],
                     selector=np.array(six.sha(vs.ADAPTIVE_TREE)))
    print("fixed, stream, remaining", ok[:fixed].sum(), ok[fixed:].sum(), (need & ~ok).sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    build = args.output / "build"
    build.mkdir(parents=True, exist_ok=True)
    solve(args.config, args.output, audit.compile_native(build), args.threads)
