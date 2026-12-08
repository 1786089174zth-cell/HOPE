"""Regression checks around the four thresholds using the locked prefix of 832916."""

import argparse
import os
from pathlib import Path
import numpy as np
from analyze import read_flights, save_csv
from native_parity import compare
from supermimic_hope.core.causal_stream import replay_revision_info, timeline
from supermimic_hope.core.verified_strokes import StrokeSelector, TREE
from supermimic_hope.core import mixed_six

p = argparse.ArgumentParser(__doc__)
for key in ("root", "probe", "bundle"):
    p.add_argument(key, type=Path)
args = p.parse_args()
os.environ["HOPE_EXPERIMENT_TWO_PACKET"] = "1"
cfg, raw = read_flights()
selector = StrokeSelector(mixed_six.sha(TREE))
prefix = raw[832916][0][:12].copy()
base_y = prefix[9, 6]
rows = []
for name, field, value, adjust, expected in [
    ("original", 0, 0, False, True),
    ("generation_60ms", 0, 0.060, True, True),
    ("generation_60.1ms", 0, 0.0601, True, False),
    ("YZ_30mm", 7, 0.030, True, True),
    ("YZ_30.1mm", 7, 0.0301, True, False),
    ("absolute_hit_20ms", 4, 0.020, True, True),
    ("absolute_hit_20.1ms", 4, 0.0201, True, False),
    ("lateral_50mm", 6, 0.050, False, True),
    ("lateral_50.1mm", 6, 0.0501, False, False),
    ("invalid_after_confirmation_candidate_same_tick", 0, 0, False, False),
    ("interrupted_invalid", 0, 0, False, False),
    ("velocity_invalid", 0, 0, False, False),
    ("expired", 0, 0, False, False),
    ("only_one_independent_packet", 0, 0, False, False),
    ("old_target_final_40ms", 0, 0, False, False),
]:
    e = prefix.copy()
    if field in (7, 4):
        e[-1, 6] = e[-2, 6]
    if adjust:
        e[-1, field] = e[-2, field] + value
    if field == 6:
        # Move both forecasts towards the interior of the same opposite-hand route.
        e[-2:, 6] = base_y + value
    if name == "interrupted_invalid":
        bad = e[-1].copy()
        bad[13] = 0
        e[-1, 0] += 0.020
        e = np.insert(e, len(e) - 1, bad, axis=0)
    if name == "invalid_after_confirmation_candidate_same_tick":
        bad = e[-1].copy()
        bad[13] = 0
        bad[0] += 0.001
        e = np.vstack((e, bad))
    if name == "velocity_invalid":
        e[-1, 14] = 100.0
    if name == "expired":
        e[-1, 4] = 0.39
    if name == "only_one_independent_packet":
        e = e[:-1]
    if name == "old_target_final_40ms":
        e[-2:, 0] = [0.443333333333, 0.463333333333]
    valid = e[:, 13] == 1
    routes = selector.packet_routes(e, cfg)
    audit = []
    n = 27
    timeline(
        e[valid],
        cfg,
        ticks=n,
        pose=0,
        early_prepare=True,
        routes=routes[valid],
        **replay_revision_info(e, cfg),
        audit=audit,
    )
    confirmed = any(r[2] == "confirm" for r in audit)
    assert confirmed == expected, (
        name,
        confirmed,
        [(r[0], r[2], r[-1]) for r in audit],
    )
    diffs = compare(name, 0, e, routes, n, args.probe, args.bundle, cfg)
    assert not diffs, (name, diffs[:1])
    rows.append(
        dict(
            case=name,
            expected_confirm=int(expected),
            actual_confirm=int(confirmed),
            native_mismatch_ticks=len(diffs),
        )
    )
    print(name, flush=True)
save_csv(args.root / "results/boundary_checks.csv", rows)
