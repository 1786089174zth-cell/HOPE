"""Face of each certified teacher at its strike frame against the commanded racket normal of its question.

    cd <repo>/hope_training/supermimic_hope
    python teacher_face.py <repo> <checkpoint whose task config to use> <out dir>

Teacher pose at the strike frame = six-stroke clip frame STRIKE_FRAME + full arm adapter delta_q + waist adapter
(the Hermite envelope is exactly 1 at tts=0, task.py _envelope). Racket face = wrist y axis times the public face
sign (+1 forehand, -1 backhand), as in the early-prepare reward. Commanded normal = target velocity direction
(SuperGate confirms target_n == target_v direction). Held-out split, so no expanded training bank is needed.
"""
import csv
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

repo, checkpoint, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), Path(sys.argv[3])
pkg = repo / "hope_training/supermimic_hope"
sys.path[:0] = [str(pkg), str(pkg / "tools"), str(pkg / "tools/real"), str(pkg / "tools/supergate")]
from entry_replica import CpuSim  # noqa: E402
from evaluate import from_dict  # noqa: E402
from supermimic_hope.core.trainer import TrainCfg, FourStrokeTask  # noqa: E402
from supermimic_hope.core.task import STRIKE_FRAME, NJ  # noqa: E402
from supermimic_hope.core import mixed_six  # noqa: E402

payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
cfg = from_dict(TrainCfg, payload["config"])
del payload
cfg.task.planner_replay_split = "heldout"
sim = CpuSim(4, "cpu", contact="training", friction=float(np.mean(cfg.sim.friction)), handoff=0,
             overrides={"cone": cfg.sim.cone, "impratio": cfg.sim.impratio})
sim.cfg = cfg.sim
task = FourStrokeTask(sim, cfg.task, seed=17)
names = mixed_six.NAMES

pairs = task.teacher_pairs.cpu().numpy()          # (rows, 6) -> 1-based index into teacher_params
params = task.teacher_params.cpu()
row, fam = np.nonzero(pairs)
idx = torch.as_tensor(pairs[row, fam], dtype=torch.long)
waist, dq = params[idx, :3], params[idx, 3:10]
ref = task.clip[torch.as_tensor(fam), STRIKE_FRAME].clone()
ref[:, 13 + task.arm] += dq
ref[:, 13 + task.waist_joints] += waist
base = task.clip[torch.as_tensor(fam), STRIKE_FRAME].clone()

with torch.no_grad():
    sign = torch.where(torch.as_tensor(fam) % 2 == 0, 1.0, -1.0)[:, None]
    n_teacher = task.kin(ref)[1][:, task.wrist, :, 1] * sign
    n_clip = task.kin(base)[1][:, task.wrist, :, 1] * sign
tvel = task.q_vel[torch.as_tensor(row)]
t = tvel / tvel.norm(dim=-1, keepdim=True)


def deg(u, v):
    return torch.rad2deg(torch.arccos((u * v).sum(-1).clamp(-1, 1))).numpy()


e_teacher, e_clip = deg(n_teacher, t), deg(n_clip, t)
selected = task.selector.predict(np.column_stack((task.q_pos.cpu().numpy()[row, 1:], tvel.numpy()))) == fam
out.mkdir(parents=True, exist_ok=True)
with (out / "teacher_face.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["row", "family", "name", "selected_by_planner_tree", "teacher_face_err_deg", "clip_face_err_deg",
                "speed_mps", "arm_adapter_rms_deg"])
    for i in range(len(row)):
        w.writerow([int(row[i]), int(fam[i]), names[fam[i]], int(selected[i]), f"{e_teacher[i]:.2f}", f"{e_clip[i]:.2f}",
                    f"{float(tvel[i].norm()):.3f}", f"{float(np.degrees(dq[i].square().mean().sqrt())):.2f}"])
summary = {}
for label, mask in [("all", np.ones(len(row), bool)), ("selected", selected)] + [
        (names[k], selected & (fam == k)) for k in range(6)]:
    a, c = e_teacher[mask], e_clip[mask]
    summary[label] = dict(n=int(mask.sum()), teacher_median=float(np.median(a)), teacher_p75=float(np.percentile(a, 75)),
                          teacher_p90=float(np.percentile(a, 90)), clip_median=float(np.median(c)),
                          teacher_over_20deg=float(np.mean(a > 20)))
(out / "summary.json").write_text(json.dumps(summary, indent=2))
for k, v in summary.items():
    print(f"{k:38s} n={v['n']:6d}  teacher median {v['teacher_median']:5.1f}  p75 {v['teacher_p75']:5.1f}  "
          f"p90 {v['teacher_p90']:5.1f}  >20deg {v['teacher_over_20deg']*100:4.1f}%   unadapted clip median {v['clip_median']:5.1f}")
