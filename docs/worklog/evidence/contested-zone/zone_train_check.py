"""Construct the training-split task of a fresh recipe on CPU (bank, teachers, expanded flights, stream tables).

    HOPE_EXPERIMENT_TWO_PACKET=1 HOPE_COHERENT_TWO_PACKET=1 HOPE_EXPANDED_PLANNER_BANK=<bank> \
    python zone_train_check.py <repo> <recipe.json>
"""
import json
import sys
from pathlib import Path

import numpy as np

repo, recipe = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
pkg = repo / "hope_training/supermimic_hope"
sys.path[:0] = [str(pkg), str(pkg / "tools"), str(pkg / "tools/real"), str(pkg / "tools/supergate")]
from entry_replica import CpuSim  # noqa: E402
from evaluate import from_dict  # noqa: E402
from supermimic_hope.core.trainer import TrainCfg, FourStrokeTask  # noqa: E402

cfg = from_dict(TrainCfg, json.loads(recipe.read_text()))
sim = CpuSim(4, "cpu", contact="training", friction=float(np.mean(cfg.sim.friction)), handoff=0,
             overrides={"cone": cfg.sim.cone, "impratio": cfg.sim.impratio})
sim.cfg = cfg.sim
task = FourStrokeTask(sim, cfg.task, seed=cfg.seed)
fam = task.q_family.cpu().numpy()
pos = task.q_pos.cpu().numpy()
lo, hi, zmin = cfg.task.verified_backhand_zone or (-0.475, -0.275, 1.0)
inside = (pos[:, 1] >= lo) & (pos[:, 1] <= hi) & (pos[:, 2] >= zmin)
print("zone", cfg.task.verified_backhand_zone, "fixed-command questions in zone", int(inside.sum()),
      "forehand among them", int((fam[inside] % 2 == 0).sum()))
codes = task.causal.pose_tables[:, :, 0, 10].cpu().numpy()
intercept = task.causal.intercept.cpu().numpy()
z_in = (intercept[:, 1] >= lo) & (intercept[:, 1] <= hi) & (intercept[:, 2] >= zmin)
print("stream flights", codes.shape[1], "in zone", int(z_in.sum()),
      "locked forehand in zone (any pose)", int(((codes[:, z_in] % 2 == 1) & (codes[:, z_in] > 0)).any(0).sum()))
print("stream pools", [len(p) for p in task.causal.pools], "revision pools", [len(p) for p in task.causal.revisions])
print("stream teacher pools", [len(p) for p in task.stream_teacher_pools])
print("family weights", task.family_weights.cpu().tolist() if getattr(task, "family_weights", None) is not None else None)
