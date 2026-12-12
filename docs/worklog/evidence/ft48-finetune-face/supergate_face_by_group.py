"""SuperGate native: first-contact face error per policy group (run.json policy_groups, six shards each)."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

for folder in map(Path, sys.argv[1:]):
    run = json.loads((folder / "run.json").read_text())
    for g, group in enumerate(run["policy_groups"]):
        err, legal, shots = [], 0, 0
        for shard in range(6 * g, 6 * g + 6):
            kin = folder / f"env-{shard}-kinematics.csv"
            res = folder / f"env-{shard}-results.csv"
            if not kin.exists():
                continue
            seen = set()
            with kin.open(encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    if r["event"] == "contact" and r["shot"] not in seen:
                        seen.add(r["shot"])
                        err.append(float(r["n_error_deg"]))
            with res.open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
                shots += len(rows)
                legal += sum(int(r["legal"]) for r in rows)
        if err:
            e = np.array(err)
            print(f"{folder.parent.name}/{folder.name}  {group['label']:40s} legal {legal}/{shots}  contacts {len(e)}  "
                  f"face median {np.median(e):5.1f}  p75 {np.percentile(e, 75):5.1f}  <10deg {np.mean(e < 10)*100:4.1f}%")
