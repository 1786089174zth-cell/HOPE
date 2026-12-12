"""Replay existing FT48 fixed-shot IK through the v9 contact and flight checks.

This is a teacher feasibility audit, not a policy evaluation. All rows are
also tested on the full-strength 380 ms preparation as a counterfactual.
The contact stencil is the same in every notice bucket.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import verify_six_bank as verify


@torch.inference_mode()
def audit(recipe, native, output, threads, base_ik=False):
    clock = verify.Clocks(recipe, native, threads, cpu=True, base_ik=base_ik)
    task = clock.task
    if not task.cfg.shared_forehands or task.cfg.planner_replay_split != "train":
        raise ValueError("Expected v9 training teachers")
    failed = 0
    for f in (2, 4):
        rows = task.teacher_pools[f]
        if not len(rows) or not torch.all(rows < task.professor_count):
            raise ValueError("Expected fixed FT48 rows")
        pairs = task.teacher_pairs[rows, f].long()
        if not (pairs > 0).all():
            raise ValueError("Missing teacher")
        params = task.teacher_params[pairs].numpy()
        command = task.q_vel[rows].numpy()
        questions = np.column_stack((task.q_pos[rows], task.q_vin[rows], task.q_spin[rows],
                                     np.zeros(len(rows))))
        notice = task.q_lead[rows].numpy()
        # Per-shot IK uses exactly the same envelope, regardless of the backswing.
        for base in (task.fast_clip, task.shared_base, task.clip):
            torch.testing.assert_close(base[f, 55:], task.original_clip[f, 55:], rtol=0, atol=0)
        from refit_shared_contact import recovery_grid
        lift = np.zeros(len(rows), np.float32) if task.forehand_lift is None else task.forehand_lift[pairs].numpy()
        grades = np.zeros(len(rows), np.int8)
        landings = np.full((len(rows), 2), np.nan, np.float32)
        base = clock.whole_grids[f], clock.gate_pos[f], clock.gate_vel[f]
        for amp in np.unique(lift):
            ids = np.flatnonzero(lift == amp)
            if amp:
                clock.whole_grids[f], clock.gate_pos[f], clock.gate_vel[f] = recovery_grid(clock, f, float(amp))
            for start in range(0, len(ids), 2048):
                j = ids[start:start+2048]
                pose, speed = clock.exact_pose(f, params[j], questions[j], command[j])
                grades[j], landings[j] = clock.grade(f, params[j], questions[j], command[j], notice[j], pose, speed)
            clock.whole_grids[f], clock.gate_pos[f], clock.gate_vel[f] = base
        failed += int(np.count_nonzero(grades != verify.PASS))
        raw = task.raw_bank_rows[rows.numpy()]
        active = (notice >= .36-1e-6) & (notice <= .44+1e-6)
        print(f+1, len(rows), Counter(verify.STAGES[s] for s in grades),
              "in window", active.sum(), "verified", (active & (grades == verify.PASS)).sum(), flush=True)
        verify.atomic_npz(output/f"fixed{f+1}.npz", raw=raw, params=params, command=command, notice=notice,
                          question=questions, stage=grades, landing=landings, amp=lift,
                          base=clock.base[f], envelope=clock.weights[f].numpy(), grid=clock.mesh_grids[f])
    if failed and not base_ik:
        raise ValueError(f"{failed} fixed teachers failed, inspect per-row stages before use")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--base-ik", action="store_true", help="Collect failures before the V9 supplement")
    args = parser.parse_args()
    build = args.output.resolve()/"build"
    build.mkdir(parents=True, exist_ok=True)
    audit(args.recipe, verify.compile_native(build), args.output, args.threads, args.base_ik)
