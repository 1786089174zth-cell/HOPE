"""Where do recorded six-stroke flights change hand? Bin by the true strike point (lateral offset from the split, height).

    cd hope_training/supermimic_hope
    HOPE_EXPERIMENT_TWO_PACKET=1 PYTHONPATH=. python3 ../../docs/worklog/evidence/contested-zone/zone_flips.py <out.csv> heldout heldout_late

Per flight, up to the strike tick, through the training timeline() (early prepare, selector routes):
  pre_flips  - changes of the provisional hand (column 11 parity) before the hand lock
  post_flips - changes of the locked hand (column 8) after the lock (two-packet confirmed opposite target)
  wrong_hand - hand finally locked differs from the side of the true strike point
  lock_lead  - time before the strike when the hand locked
"""
import csv
import json
import os
import sys
import types

try:
    import torch  # noqa: F401
except ImportError:
    sys.modules["torch"] = types.ModuleType("torch")
import numpy as np  # noqa: E402

from supermimic_hope.core import mixed_six as six  # noqa: E402
from supermimic_hope.core.causal_stream import replay_revision_info, timeline  # noqa: E402
from supermimic_hope.core.verified_strokes import StrokeSelector, TREE  # noqa: E402

cfg = json.loads((six.ASSETS / "contract_v2.json").read_text())
# HOPE_ZONE="y_lo,y_hi,z_min" replays with the forced-backhand zone.
ZONE = tuple(float(v) for v in os.environ.get("HOPE_ZONE", "").split(",") if v)
selector = StrokeSelector(six.sha(TREE), ZONE)
DT, SPLIT = 0.02, cfg["split_y"]
out_path, archives = sys.argv[1], sys.argv[2:] or ["heldout"]
rows = []
for archive in archives:
    with six.flight_archive(archive) as z:
        truth, offsets, packets, match = z["truth"], z["offsets"], z["packets"], z["match"]
    for i in np.flatnonzero(match):
        flight = packets[offsets[i]:offsets[i + 1]]
        events = flight[flight[:, 13] == 1]
        if not len(events):
            continue
        routes = selector.packet_routes(events, cfg)
        info = replay_revision_info(flight, cfg, DT)
        seq = timeline(events, cfg, ticks=140, pose=0, early_prepare=True, routes=routes, **info)
        strike = min(int(np.rint(truth[i, 0] / DT)), len(seq) - 1)
        seq = seq[: strike + 1]
        y, zz = float(truth[i, 2] + 0.4225), float(truth[i, 3] + 0.76)
        visible = seq[:, 9] == 1
        unlocked = visible & (seq[:, 8] == 0) & (seq[:, 11] > 0)
        hands = np.where(seq[unlocked, 11].astype(int) % 2 == 1, 1, -1)
        locked = seq[seq[:, 8] != 0, 8]
        lock_tick = int(np.argmax(seq[:, 8] != 0)) if len(locked) else -1
        true_side = 1 if y <= SPLIT else -1
        rows.append(dict(
            archive=archive, flight=int(i), y_from_split=round(y - SPLIT, 4), z=round(zz, 4),
            first_y_from_split=round(float(events[0, 6] - cfg["home_y"] - SPLIT), 4) if "home_y" in cfg else "",
            pre_flips=int(np.count_nonzero(np.diff(hands))) if len(hands) > 1 else 0,
            post_flips=int(np.count_nonzero(np.diff(locked))) if len(locked) > 1 else 0,
            final_hand=int(locked[-1]) if len(locked) else 0, true_side=true_side,
            wrong_hand=int(len(locked) > 0 and int(locked[-1]) != true_side),
            lock_lead_s=round((strike - lock_tick) * DT, 3) if lock_tick >= 0 else "",
        ))
with open(out_path, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

r = {k: np.array([x[k] for x in rows], dtype=float) for k in ("y_from_split", "z", "pre_flips", "post_flips", "wrong_hand")}
ybins = [-9, -0.30, -0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 9]
zbins = [0, 1.0, 1.15, 1.30, 9]
print(f"{len(rows)} flights; split_y {SPLIT}; zone {ZONE}; y<0 = forehand side")
print("cell: flights / any hand change % / wrong final hand %")
head = "y-from-split \\ z  " + "".join(f"{f'[{zbins[j]:.2f},{zbins[j+1]:.2f})':>22s}" for j in range(len(zbins) - 1))
print(head)
for a, b in zip(ybins[:-1], ybins[1:]):
    cells = []
    for c, d in zip(zbins[:-1], zbins[1:]):
        m = (r["y_from_split"] >= a) & (r["y_from_split"] < b) & (r["z"] >= c) & (r["z"] < d)
        n = int(m.sum())
        if n:
            change = np.mean((r["pre_flips"][m] + r["post_flips"][m]) > 0) * 100
            cells.append(f"{n:5d} /{change:5.1f}% /{np.mean(r['wrong_hand'][m]) * 100:5.1f}%")
        else:
            cells.append(f"{'-':>20s}")
    print(f"[{a:+.2f},{b:+.2f})".ljust(18) + "".join(f"{c:>22s}" for c in cells))
