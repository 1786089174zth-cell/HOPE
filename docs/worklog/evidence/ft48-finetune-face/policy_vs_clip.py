"""Per stroke: the policy's contact face error (FT48 eval balls.csv) against teacher and unadapted-clip face errors."""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

teacher_csv, out = Path(sys.argv[1]), Path(sys.argv[2])
balls = sys.argv[3:]
names = ["stand_forehand", "stand_backhand", "stand_forehand_video", "step_backhand",
         "stand_forehand_right_load_smooth", "stand_backhand_left_load"]
t = defaultdict(lambda: defaultdict(list))
with teacher_csv.open(encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if r["selected_by_planner_tree"] == "1":
            k = int(r["family"])
            t[k]["teacher"].append(float(r["teacher_face_err_deg"]))
            t[k]["clip"].append(float(r["clip_face_err_deg"]))
            t[k]["adapter"].append(float(r["arm_adapter_rms_deg"]))
lines = []
for path in balls:
    p = defaultdict(list)
    legal = defaultdict(list)
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["contact_face_deg"]:
                p[int(r["action"]) - 1].append(float(r["contact_face_deg"]))
            legal[int(r["action"]) - 1].append(int(r["legal"]))
    lines.append(f"== {path}")
    lines.append(f"{'stroke':34s} {'n':>4s} {'legal%':>6s} {'policy face':>11s} {'teacher':>8s} {'clip':>6s} {'adapter rms':>11s}")
    for k in range(6):
        if not p[k]:
            continue
        lines.append(f"{names[k]:34s} {len(legal[k]):4d} {100*np.mean(legal[k]):6.1f} {np.median(p[k]):11.1f} "
                     f"{np.median(t[k]['teacher']):8.1f} {np.median(t[k]['clip']):6.1f} {np.median(t[k]['adapter']):11.1f}")
    allp = [x for v in p.values() for x in v]
    lines.append(f"{'all':34s} {sum(len(v) for v in legal.values()):4d} {'':6s} {np.median(allp):11.1f}")
text = "\n".join(lines)
print(text)
(out / "policy_vs_clip.txt").write_text(text + "\n", encoding="utf-8")
