"""At first contact in SuperGate kinematics: commanded normal vs commanded velocity direction, and the racket face against each."""
import csv
import sys
from pathlib import Path

import numpy as np


def vec(r, name):
    return np.array([float(r[name + a]) for a in "xyz"])


def ang(u, v):
    c = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


for folder in map(Path, sys.argv[1:]):
    rows = []
    for f in sorted(folder.glob("env-*-kinematics.csv")):
        seen = set()
        with f.open(encoding="utf-8-sig", newline="") as s:
            for r in csv.DictReader(s):
                if r["event"] == "contact" and r["shot"] not in seen:
                    seen.add(r["shot"])
                    tn, tv, rn = vec(r, "target_n_"), vec(r, "target_v_"), vec(r, "racket_n_")
                    rows.append((ang(tn, tv), ang(rn, tn), ang(rn, tv), float(r["n_error_deg"]), np.linalg.norm(tv)))
    a = np.array(rows)
    q = lambda x: f"median {np.median(x):5.1f}  p25 {np.percentile(x, 25):5.1f}  p75 {np.percentile(x, 75):5.1f}  p90 {np.percentile(x, 90):5.1f}"
    print(f"== {folder}  ({len(a)} contacts)")
    print("  commanded normal vs commanded velocity direction:", q(a[:, 0]))
    print("  racket face vs commanded normal (n_error_deg)   :", q(a[:, 3]))
    print("  racket face vs commanded velocity direction     :", q(a[:, 2]))
    print("  commanded speed m/s                             :", q(a[:, 4]))
