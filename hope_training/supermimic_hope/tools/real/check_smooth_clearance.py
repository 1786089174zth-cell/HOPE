"""Recheck the changed pre-impact portion of every available v7 train teacher."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import verify_six_bank as verify


def check(recipe, native, out, threads):
    clock = verify.Clocks(recipe, native, threads, cpu=True)
    task = clock.task
    assert task.cfg.smooth_forehands and task.cfg.planner_replay_split == "train"
    failures = []
    for f in (2, 4):
        pairs = task.teacher_pairs[:, f].numpy()
        rows = np.flatnonzero(pairs)
        bad_limits = bad_gap = 0
        # 10 ms reference grid. At -100 ms the original Hermite trajectory resumes.
        grid = np.ascontiguousarray(clock.whole_grids[f][:2*(verify.STRIKE_FRAME-5)])
        for start in range(0, len(rows), 1024):
            idx = rows[start:start+1024]
            params = task.teacher_params[pairs[idx]].numpy()
            limits = clock.check_limits(f, params)
            clear = clock.native.clear(grid, params).astype(bool)
            bad_limits += int((~limits).sum())
            bad_gap += int((~clear).sum())
            for j in np.flatnonzero(~(limits & clear)):
                failures.append((task.raw_bank_rows[idx[j]], f+1, int(limits[j]), int(clear[j])))
        print(f+1, len(rows), "limit failures", bad_limits, "clearance failures", bad_gap, flush=True)
    np.savetxt(out/"failed.csv", np.asarray(failures, dtype=np.int64).reshape(-1, 4),
               delimiter=",", fmt="%d", header="raw,stroke,limits,clearance")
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
