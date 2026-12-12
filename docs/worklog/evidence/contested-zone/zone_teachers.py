"""Question-bank and certified-teacher coverage per hand near the split, and the stroke tree's hand.

    cd hope_training/supermimic_hope
    python zone_teachers.py <repo> <checkpoint for the task config> <out dir>

Held-out split (its teachers are local; the training split needs the expanded bank). Position = public FT48
target (y relative to HOME, world z). A row "has FH" when any forehand family (0, 2, 4) has a certified teacher.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch

repo, checkpoint, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), Path(sys.argv[3])
pkg = repo / "hope_training/supermimic_hope"
sys.path[:0] = [str(pkg), str(pkg / "tools"), str(pkg / "tools/real"), str(pkg / "tools/supergate")]
from entry_replica import CpuSim  # noqa: E402
from evaluate import from_dict  # noqa: E402
from supermimic_hope.core.trainer import TrainCfg, FourStrokeTask  # noqa: E402

payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
cfg = from_dict(TrainCfg, payload["config"])
del payload
cfg.task.planner_replay_split = "heldout"
sim = CpuSim(4, "cpu", contact="training", friction=float(np.mean(cfg.sim.friction)), handoff=0,
             overrides={"cone": cfg.sim.cone, "impratio": cfg.sim.impratio})
sim.cfg = cfg.sim
task = FourStrokeTask(sim, cfg.task, seed=17)

SPLIT = -0.275
pos, vel = task.q_pos.cpu().numpy(), task.q_vel.cpu().numpy()
pairs = task.teacher_pairs.cpu().numpy()
y, z = pos[:, 1] - SPLIT, pos[:, 2]
tree = task.selector.predict(np.column_stack((pos[:, 1:], vel)))
has_fh, has_bh = pairs[:, 0::2].any(1), pairs[:, 1::2].any(1)
tree_fh = tree % 2 == 0
out.mkdir(parents=True, exist_ok=True)
with (out / "zone_teachers.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["row", "y_from_split", "z", "tree_family", "has_fh_teacher", "has_bh_teacher"])
    for i in range(len(y)):
        w.writerow([i, f"{y[i]:.4f}", f"{z[i]:.4f}", int(tree[i]), int(has_fh[i]), int(has_bh[i])])

ybins = [-9, -0.30, -0.20, -0.10, 0.0, 0.10, 0.20, 0.30, 9]
zbins = [0, 1.0, 1.15, 1.30, 9]
lines = [f"{len(y)} held-out bank rows. cell: rows | tree picks FH % | rows with FH teacher % | with BH teacher %"]
lines.append("y-from-split \\ z  " + "".join(f"{f'[{a:.2f},{b:.2f})':>30s}" for a, b in zip(zbins[:-1], zbins[1:])))
for a, b in zip(ybins[:-1], ybins[1:]):
    cells = []
    for c, d in zip(zbins[:-1], zbins[1:]):
        m = (y >= a) & (y < b) & (z >= c) & (z < d)
        n = int(m.sum())
        cells.append(f"{n:5d} | {tree_fh[m].mean()*100:3.0f} | {has_fh[m].mean()*100:3.0f} | {has_bh[m].mean()*100:3.0f}"
                     if n else "-")
    lines.append(f"[{a:+.2f},{b:+.2f})".ljust(18) + "".join(f"{c:>30s}" for c in cells))
text = "\n".join(lines)
print(text)
(out / "zone_teachers.txt").write_text(text + "\n", encoding="utf-8")
