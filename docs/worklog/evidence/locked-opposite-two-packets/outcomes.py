"""For the eight changed scores, recover outgoing velocity and the interpolated net/landing event."""

import argparse
import csv
import sys
from pathlib import Path
import numpy as np
from analyze import read_npz, save_csv

p = argparse.ArgumentParser(__doc__)
p.add_argument("root", type=Path)
root = p.parse_args().root.resolve()
sys.path.insert(0, str(root.parent / "ft48-frozen-collision-kPgSpH"))
from physics import flights

sys.path.insert(0, str(root.parent / "remaining38-s17-7csZuc"))
from geom import closest

out = []
with (root / "results/by_attempt.csv").open() as f:
    for r in csv.DictReader(f):
        if r["A_result"] == r["B_result"]:
            continue
        ix = int(r["attempt"]) - 1
        j = ix % 48
        for arm in "AB":
            z = read_npz(root / arm / f"continuous-{ix - j:03d}.npz")
            hit = bool(z["touch"][j])
            g = closest(
                z["state"][j], z["center"][j], z["vin"][j], z["spin"][j], z["offset"][j]
            )
            row = dict(
                question=int(r["question"]),
                attempt=ix + 1,
                arm=arm,
                result=r[arm + "_result"],
                first_touch_ms=r[arm + "_first_touch_ms"],
                min_surface_distance_cm=g[0] if not hit else 0.0,
                launch_to_true_crossing_ms=r["true_crossing_ms"],
                true_plane_z=z["center"][j, 2],
            )
            k = np.flatnonzero(z["public"][j, :, 9])
            row["last_target_z"] = z["public"][j, k[-1], 2]
            row["last_target_time_ms"] = (
                float(r["anchor_ms"]) + 1000 * z["public"][j, k[-1], 6]
            )
            if hit:
                a = flights(
                    z["point"][j : j + 1],
                    z["out_velocity"][j : j + 1],
                    z["out_spin"][j : j + 1],
                )
                assert bool(a["legal"][0]) == bool(z["legal"][j])
                np.testing.assert_allclose(a["landing"][0, :2], z["xy"][j])
            row.update(
                outcome=str(a["outcome"][0]) if hit else "miss",
                net_z=a["net"][0, 2] if hit and np.isfinite(a["net"][0, 2]) else "",
                land_x=r[arm + "_land_x"],
                land_y=r[arm + "_land_y"],
            )
            for d, v in zip("xyz", z["out_velocity"][j]):
                row["outgoing_v" + d] = v if hit else ""
            out.append(row)
save_csv(root / "results/changed_outcomes.csv", out)
