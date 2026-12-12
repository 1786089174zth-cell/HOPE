"""Build the held-out training task with and without the zone and compare stroke labels, teachers and stream tables.

    python zone_task_check.py <repo> <checkpoint for the task config> Y_LO Y_HI Z_MIN
"""
import sys
from pathlib import Path

import numpy as np
import torch

repo, checkpoint = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
zone = tuple(float(v) for v in sys.argv[3:6])
pkg = repo / "hope_training/supermimic_hope"
sys.path[:0] = [str(pkg), str(pkg / "tools"), str(pkg / "tools/real"), str(pkg / "tools/supergate")]
from entry_replica import CpuSim  # noqa: E402
from evaluate import from_dict  # noqa: E402
from supermimic_hope.core.trainer import TrainCfg, FourStrokeTask  # noqa: E402

payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
base = payload["config"]
del payload
tasks = {}
for name, z in (("plain", ()), ("zone", zone)):
    cfg = from_dict(TrainCfg, base)
    cfg.task.planner_replay_split = "heldout"
    cfg.task.verified_backhand_zone = z
    sim = CpuSim(4, "cpu", contact="training", friction=float(np.mean(cfg.sim.friction)), handoff=0,
                 overrides={"cone": cfg.sim.cone, "impratio": cfg.sim.impratio})
    sim.cfg = cfg.sim
    tasks[name] = FourStrokeTask(sim, cfg.task, seed=17)
a, b = tasks["plain"], tasks["zone"]
fa, fb = a.q_family.cpu().numpy(), b.q_family.cpu().numpy()
pos = b.q_pos.cpu().numpy()
changed = fa != fb
print(f"held-out questions {len(fa)}; stroke changed {changed.sum()} (all FH->BH: {bool(((fa[changed] % 2 == 0) & (fb[changed] % 2 == 1)).all())})")
print("  changed rows y range (HOME) %.3f..%.3f, z min %.3f" % (pos[changed, 1].min(), pos[changed, 1].max(), pos[changed, 2].min()))
print("  from", np.bincount(fa[changed], minlength=6).tolist(), "to", np.bincount(fb[changed], minlength=6).tolist())
ta, tb = a.has_teacher.cpu().numpy(), b.has_teacher.cpu().numpy()
print(f"  teacher kept on changed rows {tb[changed].mean()*100:.1f}% (plain {ta[changed].mean()*100:.1f}%)")
ca, cb = a.causal, b.causal
la, lb = ca.pose_tables[0, :, 0, 10].cpu().numpy(), cb.pose_tables[0, :, 0, 10].cpu().numpy()
assert np.array_equal(ca.raw_rows, cb.raw_rows)
diff = la != lb
print(f"recorded stream flights {len(la)}; final locked stroke changed on {diff.sum()} "
      f"(FH->BH {int(((la[diff] % 2 == 1) & (lb[diff] % 2 == 0)).sum())})")
hand_a = np.where(ca.pose_tables[0, :, :, 8].cpu().numpy() != 0, ca.pose_tables[0, :, :, 8].cpu().numpy(), np.nan)
print("pools per stroke plain", [len(p) for p in ca.pools], "zone", [len(p) for p in cb.pools])
