"""Compare the production C++ wire receiver/ONNX observations with the Python training timeline."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

pkg = Path(__file__).resolve().parents[4] / "hope_training/supermimic_hope"
sys.path.insert(0, str(pkg))
from supermimic_hope.core import mixed_six
from supermimic_hope.core.causal_stream import timeline
from supermimic_hope.core.verified_strokes import StrokeSelector, TREE


def compare(label, events, n, flight=1):
    ticks = np.ceil((events[:, 0] + cfg["transport_s"] + cfg["solve_s"]) / dt - 1e-8).astype(int)
    lines = []
    for k in range(n):
        ix = np.flatnonzero(ticks == k)
        if len(ix):
            j = ix[-1]
            ev = events[j]
            line = [
                flight,
                j + 1,
                ev[6] - cfg["home_y"],
                ev[7] + cfg["table_z"],
                *ev[14:17],
                ev[4] - k * dt,
            ]
        else:
            line = [flight, 0, 0, 0, 0, 0, 0, 0]
        lines.append(" ".join(map(str, line)))
    p = subprocess.run(
        [args.probe, args.bundle / "exported/policy.onnx", args.bundle / "params/deploy.yaml"],
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    actual = [
        line.split()
        for line in p.stdout.splitlines()
        if line.split() and line.split()[0].isdigit() and len(line.split()) == 9
    ]
    assert len(actual) == n, (label, len(actual), n, p.stderr[-700:])
    pose = int(actual[0][1])
    ref = timeline(
        events,
        cfg,
        ticks=n,
        pose=pose,
        early_prepare=True,
        routes=selector.packet_routes(events, cfg),
    )
    first = None
    errors = []
    for k, (raw, r) in enumerate(zip(actual, ref)):
        _, _, radius, code, x, y, z, tts = map(float, raw[:8])
        visible = bool(r[9])
        expected = int(r[10] or -(r[11] + 6 * bool(r[8]))) if visible else 0
        diff = (
            [abs(x - r[0]), abs(y - r[1]), abs(z - r[2]), abs(tts - (r[6] - k * dt))]
            if visible
            else [0] * 4
        )
        if visible and first is None:
            first = k
        ok = bool(radius) == visible and code == expected and max(diff) < 2e-5
        if not ok:
            errors.append(k)
        rows.append(
            dict(
                case=label,
                tick=k,
                time_since_launch_ms=k * 20,
                packet_revision=lines[k].split()[1],
                replay_visible=int(visible),
                online_visible=int(bool(radius)),
                replay_x=r[0],
                replay_y=r[1],
                replay_z=r[2],
                replay_absolute_strike_s=r[6],
                online_x=x if radius else "",
                online_y=y if radius else "",
                online_z=z if radius else "",
                online_absolute_strike_s=round(tts + k * dt, 8) if radius else "",
                replay_action=expected,
                online_action=int(code),
                equal=int(ok),
                status=raw[-1],
            )
        )
    return dict(ticks=n, first_accepted_tick=first, mismatch_ticks=errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("probe", "bundle", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    cfg = json.loads((mixed_six.ASSETS / "contract_v2.json").read_text())
    selector = StrokeSelector(mixed_six.sha(TREE))
    dt = 0.02
    rows = []
    result = {}
    with mixed_six.flight_archive("heldout") as z, np.load(mixed_six.FT48) as ft:
        ids = z["rows"].astype(int) + len(ft["qualified"])
        for q in [691961, 1044061, 1044098, 1044139, 986941, 1044177]:
            i = np.flatnonzero(ids == q).item()
            e = z["packets"][z["offsets"][i] : z["offsets"][i + 1]]
            result[str(q)] = compare(
                str(q), e[e[:, 13] == 1], int(np.rint(z["truth"][i, 0] / dt)) + 1
            )
    # Strictly inside/outside each expanded face by one micrometre. Use a real
    # on-wire velocity with an in-range strike deadline; only vary y and z.
    for axis in ["y_min", "y_max", "z_min", "z_max"]:
        side = int(axis != "y_min")
        bounds = cfg["position_support"][side]
        dim = 0 if axis.startswith("y") else 1
        sign = -1 if axis.endswith("min") else 1
        edge = bounds[2 + 2 * dim + int(sign == 1)]
        seq = []
        for tick, delta in [
            (3, 0.052),
            (4, 0.050001),
            (6, 0.049999),
            (9, 0.035),
            (20, 0.04),
            (23, -0.002),
        ]:
            yz = [-0.6 if side == 0 else 0.28, 1.05]
            yz[dim] = edge + sign * delta
            ev = np.zeros(17)
            ev[0] = tick * dt - 0.035
            ev[4] = 1.25
            ev[6:8] = [yz[0] + cfg["home_y"], yz[1] - cfg["table_z"]]
            ev[13:17] = [1, 1.4, 0.18, 0.75]
            seq.append(ev)
        result[axis] = compare(axis, np.array(seq), 26)
        assert result[axis]["first_accepted_tick"] == 6
    # A single live mailbox holds the consumed identity even after a swing and
    # a long empty interval. A different flight ID must receive a fresh margin.
    commands = {
        3: (1, 1, 0.689, 0.34),
        4: (1, 2, 0.695, 0.32),
        13: (1, 3, 0.697, 0.14),
        105: (1, 4, 0.69, 0.82),
        110: (2, 1, 0.695, 0.72),
        111: (2, 2, 0.700, 0.70),
        114: (2, 3, 0.53, 0.64),
    }
    lines = []
    for k in range(128):
        fid, revision, y, tts = commands.get(k, (1, 0, 0, 0))
        lines.append(f"{fid} {revision} {y} 1.05 1.4 .18 .75 {tts}")
    wire = subprocess.run(
        [args.probe, args.bundle / "exported/policy.onnx", args.bundle / "params/deploy.yaml"],
        text=True,
        input="\n".join(lines),
        capture_output=True,
        check=True,
    )
    trace = [
        line.split()
        for line in wire.stdout.splitlines()
        if line.split() and line.split()[0].isdigit() and len(line.split()) == 9
    ]
    assert len(trace) == 128
    assert all(
        float(trace[k][2]) > 0 and abs(float(trace[k][5]) - 0.689) < 1e-6 for k in (3, 4, 13)
    )
    assert all(float(trace[k][2]) == 0 for k in range(105, 110))
    assert all(
        float(trace[k][2]) > 0 and abs(float(trace[k][5]) - 0.695) < 1e-6 for k in (110, 111)
    )
    assert abs(float(trace[114][5]) - 0.53) < 1e-6
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "flight_identity.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["tick", "flight_id_on_wire", "revision_on_wire", "actor_visible", "actor_y", "status"]
        )
        for k, r in enumerate(trace):
            fid, rev, *_ = commands.get(k, ("", 0, 0, 0))
            writer.writerow(
                [k, fid, rev, int(float(r[2]) > 0), r[5] if float(r[2]) > 0 else "", r[-1]]
            )
    with (args.out / "receiver_ticks.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "receiver_parity.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    assert not any(v["mismatch_ticks"] for v in result.values())
