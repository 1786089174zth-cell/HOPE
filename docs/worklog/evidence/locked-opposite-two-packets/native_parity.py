"""Send original generation stamps and flight/revision identities through the native receiver."""

import argparse
import csv
import os
import subprocess
from pathlib import Path

import numpy as np
from analyze import read_flights, save_csv
from supermimic_hope.core.causal_stream import replay_revision_info, timeline


def compare(q, pose, events, routes, n, probe, bundle, cfg):
    dt = 0.020
    valid = events[:, 13] == 1
    ref = timeline(
        events[valid],
        cfg,
        pose=pose,
        ticks=n,
        early_prepare=True,
        routes=routes[valid],
        **replay_revision_info(events, cfg),
    )
    lines = [
        str(len(cfg["pose_joints"]))
        + " "
        + " ".join(
            f"{i} {v}" for i, v in zip(cfg["pose_joints"], cfg["pose_anchors"][pose])
        )
    ]
    wire_revisions = np.cumsum(valid)
    arrivals = np.ceil(
        (events[:, 0] + cfg["transport_s"] + cfg["solve_s"]) / dt - 1e-8
    ).astype(int)
    for k in range(n):
        indices = np.flatnonzero(arrivals == k)
        lines.append(str(len(indices)))
        for j in indices:
            ev = events[j]
            if not valid[j]:
                # The invalid wire event carries no target. Archive placeholders
                # may be NaN, which formatted C++ stream extraction cannot read.
                lines.append(f"1 -1 0 0 0 0 0 0 {dt * k - ev[0]}")
                continue
            line = [
                1,
                wire_revisions[j],
                ev[6] - cfg["home_y"],
                ev[7] + cfg["table_z"],
                *ev[14:17],
                ev[4] - dt * k,
                dt * k - ev[0],
            ]
            lines.append(" ".join(map(str, line)))
    proc = subprocess.run(
        [probe, bundle / "exported/policy.onnx", bundle / "params/deploy.yaml"],
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    rows = [
        s.split()
        for s in proc.stdout.splitlines()
        if len(s.split()) == 12 and s.split()[0].isdigit()
    ]
    assert len(rows) == n, (q, len(rows), proc.stderr[-600:])
    diffs = []
    for k, (line, r) in enumerate(zip(rows, ref)):
        _, measured_pose, radius, code, x, y, z, tts, vx, vy, vz = map(float, line[:11])
        assert int(measured_pose) == pose
        expected = int(r[10] or -(r[11] + 6 * bool(r[8]))) if r[9] else 0
        if not r[9]:
            error = 0.0
        else:
            error = max(
                abs(
                    np.array([x, y, z, tts + k * dt, vx, vy, vz])
                    - r[[0, 1, 2, 6, 3, 4, 5]]
                )
            )
        if bool(radius) != bool(r[9]) or code != expected or error > 2e-5:
            diffs.append((k, line[3:11], r.tolist(), line[-1]))
    return diffs


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    for key in ("root", "probe", "bundle"):
        p.add_argument(key, type=Path)
    p.add_argument("--all", action="store_true")
    args = p.parse_args()
    os.environ["HOPE_EXPERIMENT_TWO_PACKET"] = "1"
    cfg, raw = read_flights()
    rows = []
    with (args.root / "results/by_attempt.csv").open() as f:
        attempts = list(csv.DictReader(f))
    attempts.sort(key=lambda r: int(r["question"]) != 832916)
    for a in attempts:
        if not args.all and not int(a["encounter"]):
            continue
        q = int(a["question"])
        events, routes, truth = raw[q]
        n = int(np.rint(truth[0] / 0.02)) + 1
        diffs = compare(
            q, int(a["starting_pose"]), events, routes, n, args.probe, args.bundle, cfg
        )
        rows.append(
            dict(
                question=q,
                control_ticks=n,
                mismatches=len(diffs),
                first_detail=str(diffs[:1]),
            )
        )
        if diffs and sum(r["mismatches"] > 0 for r in rows) < 5:
            print(q, diffs[:2], flush=True)
        if len(rows) % 50 == 0:
            print(len(rows), flush=True)
    save_csv(args.root / "results/native_parity.csv", rows)
    print(
        "TOTAL",
        len(rows),
        sum(r["control_ticks"] for r in rows),
        sum(r["mismatches"] for r in rows),
    )
    assert not any(r["mismatches"] for r in rows)
