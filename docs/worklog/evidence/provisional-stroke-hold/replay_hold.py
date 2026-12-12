"""Replay held-out six-stroke flights through timeline() with HOPE_PROVISIONAL_HOLD_PACKETS = 0/2/3.

    cd hope_training/supermimic_hope
    PYTHONPATH=. python3 ../../docs/worklog/evidence/provisional-stroke-hold/replay_hold.py heldout heldout_late

Counts, per recorded flight up to the strike tick, how often the provisional stroke (column 11) changes
before the stroke is committed, how often it changes hand, and checks that no other column moves.
PyTorch is stubbed when absent: timeline() is NumPy-only.
"""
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
selector = StrokeSelector(six.sha(TREE))
DT = 0.02
HOLDS = (0, 2, 3)


def run(events, routes, info, hold):
    os.environ["HOPE_PROVISIONAL_HOLD_PACKETS"] = str(hold)
    return timeline(events, cfg, ticks=140, pose=0, early_prepare=True, routes=routes, **info)


for archive in sys.argv[1:] or ["heldout"]:
    with six.flight_archive(archive) as z:
        truth, offsets, packets, match = z["truth"], z["offsets"], z["packets"], z["match"]
    stats = {h: dict(changes=[], hand_flips=[], commit_jump=0, flights=0) for h in HOLDS}
    other_mismatch = 0
    for i in np.flatnonzero(match):
        flight = packets[offsets[i]:offsets[i + 1]]
        valid = flight[:, 13] == 1
        events = flight[valid]
        if not len(events):
            continue
        routes = selector.packet_routes(events, cfg)
        info = replay_revision_info(flight, cfg, DT)
        strike = int(np.rint(truth[i, 0] / DT))
        base = None
        for h in HOLDS:
            seq = run(events, routes, info, h)[: strike + 1]
            if base is None:
                base = seq
            elif not np.array_equal(np.delete(base, 11, 1), np.delete(seq, 11, 1)):
                other_mismatch += 1
            prov = np.flatnonzero((seq[:, 9] == 1) & (seq[:, 10] == 0) & (seq[:, 11] > 0))
            col = seq[prov, 11].astype(int)
            s = stats[h]
            s["flights"] += 1
            s["changes"].append(int(np.count_nonzero(np.diff(col))) if len(col) > 1 else 0)
            s["hand_flips"].append(int(np.count_nonzero(np.diff(col % 2))) if len(col) > 1 else 0)
            committed = np.flatnonzero(seq[:, 10] > 0)
            if len(committed) and len(prov) and prov[-1] == committed[0] - 1 and col[-1] != int(seq[committed[0], 10]):
                s["commit_jump"] += 1
    os.environ.pop("HOPE_PROVISIONAL_HOLD_PACKETS", None)
    print(f"== {archive}: {stats[HOLDS[0]]['flights']} flights, rows differing outside column 11: {other_mismatch}")
    for h, s in stats.items():
        c, f = np.array(s["changes"]), np.array(s["hand_flips"])
        print(f"  hold={h}: provisional changes mean {c.mean():.2f}, flights with >=2 changes {np.mean(c >= 2) * 100:.1f}%, "
              f">=4 {np.mean(c >= 4) * 100:.1f}%, max {c.max()}; hand flips mean {f.mean():.2f}, flights with any {np.mean(f > 0) * 100:.1f}%; "
              f"shown != committed at commit {s['commit_jump']}")
