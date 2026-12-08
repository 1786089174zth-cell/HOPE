"""Check the normal training task and every loaded, pose-indexed public table on CPU."""

import argparse
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("repo", "checkpoint", "bank", "out"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    pkg = args.repo.resolve() / "hope_training/supermimic_hope"
    sys.path[:0] = [str(pkg), str(pkg / "tools"), str(pkg / "tools/supergate")]
    from entry_replica import CpuSim
    from evaluate import from_dict
    from supermimic_hope.core.trainer import TrainCfg, FourStrokeTask
    from supermimic_hope.core.expanded_flights import file_sha
    from supermimic_hope.core.task import STRIKE_FRAME

    os.environ["HOPE_EXPANDED_PLANNER_BANK"] = str(args.bank.resolve())
    cfg = from_dict(
        TrainCfg, torch.load(args.checkpoint, map_location="cpu", weights_only=False)["config"]
    )
    cfg.task.planner_replay_split = "train"
    cfg.task.expanded_planner_sha256 = file_sha(args.bank / "manifest.json")
    sim = CpuSim(6, "cpu", contact="training")
    sim.cfg = cfg.sim
    torch.manual_seed(17)
    task = FourStrokeTask(sim, cfg.task, seed=17)
    c = task.causal

    def bank(k):
        return np.load(args.bank / (k + ".npy"), mmap_mode="r")

    rows = bank("row")
    tables = bank("tables")
    codes = bank("codes")
    params = bank("parameters")
    base = len(c.raw_rows) - len(rows)
    np.testing.assert_array_equal(c.raw_rows[base:], rows)
    for i in range(0, len(rows), 512):
        j = min(len(rows), i + 512)
        np.testing.assert_array_equal(
            c.pose_tables[:, base + i : base + j].numpy(), tables[i:j].transpose(1, 0, 2, 3)
        )
        paired = (task.teacher_pairs[c.rows[base + i : base + j]] != 0).numpy()
        np.testing.assert_array_equal(paired, np.isfinite(params[i:j]).all(2))
        assert np.take_along_axis(paired, codes[i:j], axis=1).all()
    for k, actual in [
        ("notice", c.notice_lead[base:]),
        ("locks", c.pose_lock_leads[:, base:].T),
        ("first_side", c.first_side[base:]),
    ]:
        np.testing.assert_array_equal(actual.numpy(), bank(k))
    teacher = np.unique(c.raw_rows[torch.cat(task.stream_teacher_pools)])
    union = torch.cat([*c.pools, *c.revisions])
    np.testing.assert_array_equal(
        torch.sort(torch.cat(c.pools)[torch.cat(c.pools) >= base]).values,
        torch.arange(base, base + len(rows)),
    )
    for family in range(6):
        np.testing.assert_array_equal(
            c.raw_rows[c.revisions[family][c.revisions[family] >= base]],
            rows[(codes[:, 0] == family) & bank("revision")],
        )
    group = np.array([np.flatnonzero(codes[:, 0] == k)[0] for k in range(6)])
    task.causal_id[:] = torch.from_numpy(base + group)
    for pose in range(3):
        task.causal_pose.fill_(pose)
        for k in range(STRIKE_FRAME + 1):
            task.k.fill_(k)
            np.testing.assert_array_equal(
                task._causal_tick().numpy(), tables[group, pose, STRIKE_FRAME - k]
            )
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out / "base.npz",
        rows=c.raw_rows[:base],
        tables=c.pose_tables[:, :base].numpy(),
        regular=torch.cat(c.pools)[torch.cat(c.pools) < base],
        revision=torch.cat(c.revisions)[torch.cat(c.revisions) < base],
    )
    report = dict(
        manifest=cfg.task.expanded_planner_sha256,
        base_traces=base,
        expanded=len(rows),
        poses=3,
        ticks=STRIKE_FRAME + 1,
        actual_train_drawable=len(np.unique(c.raw_rows[union])),
        teacher_drawable=len(teacher),
        all_expanded_pose_tables_identical_to_pack=True,
        all_expanded_locks_paired=True,
        train_getter_examples=rows[group].tolist(),
    )
    (args.out / "training_loader.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
