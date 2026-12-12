"""Pair the SuperGate hit-speed arms shot by shot: legal, contact, where non-legal contacts went, by side."""
import csv
import json
import math
import sys
from pathlib import Path

root = Path(sys.argv[1])
arms = sys.argv[2:] or ["1.0", "0.9", "0.8"]
HOME_Y, NET_X, END_X = -0.7625, 1.37, 2.74


def load(arm):
    out = {}
    for shard in range(6):
        with (root / f"scale-{arm}" / f"env-{shard}-results.csv").open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                out[(shard, int(r["shot"]))] = r
    assert len(out) == 1200
    return out


def where(r):
    if int(r["contacts"]) == 0:
        return "miss"
    if int(r["legal"]):
        return "legal"
    x, y = float(r["landing_x"]), float(r["landing_y"])
    if math.isnan(x):
        return "no_bounce"
    if x > END_X:
        return "long"
    if x < NET_X:
        return "short_or_net"
    if not -1.525 <= y <= 0.0:
        return "wide"
    return "other"


def group(r):
    side = int(r["side"])
    rel = float(r["strike_y"]) - HOME_Y
    if side == 1:
        return "forehand"
    return "backhand_waist_front" if rel <= 0.10 else "backhand_wide"


data = {a: load(a) for a in arms}
report = {}
lines = []
for a in arms:
    rows = data[a].values()
    counts = {}
    for r in rows:
        counts[where(r)] = counts.get(where(r), 0) + 1
    landing = sorted(float(r["landing_x"]) for r in rows if int(r["legal"]))
    by_group = {}
    for r in rows:
        g = group(r)
        n, legal = by_group.get(g, (0, 0))
        by_group[g] = (n + 1, legal + int(r["legal"]))
    report[a] = dict(outcomes=counts, legal_landing_x_median=landing[len(landing) // 2] if landing else None,
                     by_group={g: dict(n=n, legal=l) for g, (n, l) in by_group.items()})
    lines.append(f"scale {a}: legal {counts.get('legal', 0)}/1200, contacts {1200 - counts.get('miss', 0)}, "
                 f"non-legal contacts: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()) if k not in ('legal', 'miss'))
                 + f"; legal landing x median {report[a]['legal_landing_x_median']:.2f} m")
    lines.append("   " + "; ".join(f"{g} {l}/{n}" for g, (n, l) in sorted(by_group.items())))
base = data[arms[0]]
for a in arms[1:]:
    gained = sum(int(data[a][k]["legal"]) > int(base[k]["legal"]) for k in base)
    lost = sum(int(data[a][k]["legal"]) < int(base[k]["legal"]) for k in base)
    moved = {}
    for k in base:
        b, n = where(base[k]), where(data[a][k])
        if b != n:
            moved[f"{b}->{n}"] = moved.get(f"{b}->{n}", 0) + 1
    report[a]["paired_vs_" + arms[0]] = dict(gained=gained, lost=lost, transitions=moved)
    lines.append(f"scale {a} vs {arms[0]}: legal +{gained} -{lost}; top changes: "
                 + ", ".join(f"{k} {v}" for k, v in sorted(moved.items(), key=lambda kv: -kv[1])[:8]))
text = "\n".join(lines)
print(text)
(root / "comparison.txt").write_text(text + "\n", encoding="utf-8")
(root / "comparison.json").write_text(json.dumps(report, indent=2))

