"""Replay FT48 IK through contact, flight, joint and full-stroke clearance checks.

This is a teacher feasibility audit, not a policy evaluation. V9 replays fixed rows
on the full-strength 380 ms preparation. V10 uses the same clock at every
notice and includes available teachers for the recorded public routes.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import verify_six_bank as verify


def timing_rows(task, f):
    """Union of fixed teachers and row/family pairs in recorded training traces."""
    bank = task.causal
    rows = bank.rows
    used = torch.zeros(len(task.raw_bank_rows), dtype=torch.bool)
    used[task.teacher_pools[f]] = True
    used[rows[task.q_family[rows] == f]] = True
    for table in bank.pose_tables:
        used[rows[(table[:, :, 10] == f+1).any(dim=1)]] = True
    return torch.nonzero(used & (task.teacher_pairs[:, f] != 0)).flatten()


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
        if task.cfg.professor_timing:
            rows = timing_rows(task, f)
        pairs = task.teacher_pairs[rows, f].long()
        if not (pairs > 0).all():
            raise ValueError("Missing teacher")
        params = task.teacher_params[pairs].numpy()
        command = task.q_vel[rows].numpy()
        questions = np.column_stack((task.q_pos[rows], task.q_vin[rows], task.q_spin[rows],
                                     np.zeros(len(rows))))
        notice = task.q_lead[rows].numpy()
        # The contact stencil is shared across every notice.
        if task.cfg.professor_timing:
            torch.testing.assert_close(task.clip[f, 55:66], task.original_clip[f, 55:66], rtol=0, atol=0)
        else:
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
        prefix = "timing" if task.cfg.professor_timing else "fixed"
        verify.atomic_npz(output/f"{prefix}{f+1}.npz", raw=raw, params=params, command=command, notice=notice,
                          question=questions, stage=grades, landing=landings, amp=lift,
                          base=clock.base[f], envelope=clock.weights[f].numpy(), grid=clock.mesh_grids[f])
    if failed and not base_ik:
        raise ValueError(f"{failed} teachers failed, inspect per-row stages before use")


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
