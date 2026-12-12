"""Pair the hold arms of run_hold.py question by question: python paired.py <run dir> [holds...]."""
import csv
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
holds = sys.argv[2:] or ["0", "2", "3"]
arms = {}
for h in holds:
    rows = list(csv.DictReader((root / f"hold{h}" / "by_question.csv").open()))
    arms[h] = {r["row"]: r for r in rows}
    s = json.loads((root / f"hold{h}" / "summary.json").read_text())["suites"]["continuous"]
    print(f"hold={h}: attempts {s['attempts']} contacts {s['contacts']} legal {s['legal_returns']}")
base = arms[holds[0]]
for h in holds[1:]:
    gained = [k for k in base if arms[h][k]["legal"] == "1" and base[k]["legal"] == "0"]
    lost = [k for k in base if arms[h][k]["legal"] == "0" and base[k]["legal"] == "1"]
    cg = sum(arms[h][k]["contact"] == "1" and base[k]["contact"] == "0" for k in base)
    cl = sum(arms[h][k]["contact"] == "0" and base[k]["contact"] == "1" for k in base)
    print(f"hold={h} vs hold={holds[0]}: legal +{len(gained)} -{len(lost)}; contact +{cg} -{cl}; "
          f"gained rows {sorted(map(int, gained))}; lost rows {sorted(map(int, lost))}")
