"""Recheck the changed pre-impact portion of every available forehand teacher."""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import CubicHermiteSpline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import verify_six_bank as verify


def check(recipe, native, out, threads):
    clock = verify.Clocks(recipe, native, threads, cpu=True)
    task = clock.task
    assert task.cfg.smooth_forehands and task.cfg.planner_replay_split == "train"
    if task.cfg.professor_timing:
        raise ValueError("Use audit_shared_contact.py to verify the single V10 path and its recovery lifts")
    failures = []
    for f in (2, 4):
        pairs = task.teacher_pairs[:, f].numpy()
        rows = np.flatnonzero(pairs)
        # At -100 ms the original Hermite trajectory resumes. Check the
        # actual 10 ms pose and derivative of every deployed blend.
        count = 2*(verify.STRIKE_FRAME-5)
        grids = [(1., clock.whole_grids[f][:count])]
        if task.cfg.shared_forehands:
            from supermimic_hope import a3
            from supermimic_hope.core.mixed_six import SHARED_FOREHAND_BLENDS
            grids = []
            paths = [(w, task.shared_base[f].lerp(task.fast_clip[f], w)) for _, w in SHARED_FOREHAND_BLENDS]
            # The modified adapters are also used with regular and long-notice V8 poses.
            # Negative markers distinguish the two fallbacks in failed.csv.
            with np.load(verify.six.ASSETS/"shared_ik.npz") as patch:
                use = (patch["family"] == f) & patch["valid"]
                updated = np.searchsorted(task.raw_bank_rows, patch["raw"][use])
            paths.extend([(-1., task.clip[f]), (-2., task.original_clip[f])])
            for weight, trajectory in paths:
                blend = trajectory.cpu().numpy().astype(float)
                curve = CubicHermiteSpline(np.arange(len(blend))*task.dt, blend[:, 13:44],
                                           blend[:, 44:], axis=0)
                times = np.arange(count)*task.dt/2
                grid = clock.whole_grids[f][:count].copy()
                grid[:, 7:38] = curve(times)
                velocity = curve(times, 1)
                # Per-question IK corrections affect only the ten adapted joints.
                other = np.setdiff1d(np.arange(31), verify.ADAPTED)
                if ((grid[:, 7+other] < a3.QDES_LO[other]-1e-5).any()
                        or (grid[:, 7+other] > a3.QDES_HI[other]+1e-5).any()
                        or (np.abs(velocity[:, other]) > 16.00001).any()):
                    raise ValueError(f"Unadapted joint limit failure for {f+1}, weight {weight}")
                grids.append((weight, grid, velocity))
        for weight, grid, *rates in grids:
            if rates:
                clock.gate_pos[f][:count, :10] = clock.tensor(grid[:, 7+verify.ADAPTED])
                clock.gate_vel[f][:count, :10] = clock.tensor(rates[0][:, verify.ADAPTED])
            bad_limits = bad_gap = 0
            checked = rows if weight > 0 else updated
            for start in range(0, len(checked), 1024):
                idx = checked[start:start+1024]
                params = task.teacher_params[pairs[idx]].numpy()
                limits = clock.check_limits(f, params)
                clear = clock.native.clear(grid, params).astype(bool)
                bad_limits += int((~limits).sum())
                bad_gap += int((~clear).sum())
                for j in np.flatnonzero(~(limits & clear)):
                    failures.append((task.raw_bank_rows[idx[j]], f+1, int(limits[j]), int(clear[j]),
                                     round(100*weight)))
            print(f+1, weight, len(checked), "limit failures", bad_limits, "clearance failures", bad_gap, flush=True)
    np.savetxt(out/"failed.csv", np.asarray(failures, dtype=np.int64).reshape(-1, 5),
               delimiter=",", fmt="%d", header="raw,stroke,limits,clearance,weight_pct")
    if task.cfg.reachable and not failures:
        # Refined 3 and 5 pairs may also be used outside the smooth notice windows.
        with np.load(verify.six.ASSETS/"reachable_ik.npz") as data:
            changed = data["family"], data["params"]
        del clock, task
        original = verify.Clocks(recipe, native, threads, cpu=True, original_path=True)
        for f in (2, 4):
            params = changed[1][changed[0] == f]
            ok = original.check_limits(f, params) & original.native.clear(
                original.whole_grids[f], params).astype(bool)
            if not ok.all():
                raise ValueError("Original notice window failed clearance or joint limits")
            print(f+1, len(params), "original path passed", flush=True)
    if failures:
        raise ValueError("Unverified forehand references")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    build = args.output.resolve()/"build"
    build.mkdir(parents=True, exist_ok=True)
    check(args.recipe, verify.compile_native(build), args.output, args.threads)
