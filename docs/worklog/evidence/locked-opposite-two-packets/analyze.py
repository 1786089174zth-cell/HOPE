"""Pair attempts and audit the exact actor-visible commands from the two physical runs."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from supermimic_hope.core import mixed_six
from supermimic_hope.core.causal_stream import replay_revision_info, timeline
from supermimic_hope.core.verified_strokes import StrokeSelector, TREE


def read_flights():
    cfg = json.loads((mixed_six.ASSETS / "contract_v2.json").read_text())
    selector = StrokeSelector(mixed_six.sha(TREE))
    with mixed_six.flight_archive("heldout") as bank, np.load(mixed_six.FT48) as ft:
        packets = bank["packets"]
        routes = selector.packet_routes(packets, cfg)
        raw = {}
        for q, truth, start, end in zip(
            bank["rows"] + len(ft["qualified"]),
            bank["truth"],
            bank["offsets"],
            bank["offsets"][1:],
        ):
            raw[int(q)] = (packets[start:end], routes[start:end], truth)
    return cfg, raw


def save_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read_npz(path):
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def label(hit, legal):
    return "legal" if legal else "hit_illegal" if hit else "miss"


def analyze(root):
    os.environ["HOPE_EXPERIMENT_TWO_PACKET"] = "1"
    cfg, flights = read_flights()
    attempts, packets = [], []
    for f in sorted((root / "A").glob("*.npz")):
        a, b = read_npz(f), read_npz(root / "B" / f.name)
        for key in (
            "attempt",
            "row",
            "initial",
            "center",
            "vin",
            "spin",
            "offset",
            "pose",
            "family",
            "code",
        ):
            np.testing.assert_array_equal(a[key], b[key], err_msg=key)
        for j, q in enumerate(a["row"]):
            events, routes, truth = flights[int(q)]
            valid = events[:, 13] == 1
            audit = []
            strike = int(np.rint(truth[0] / 0.02))
            pose = max(int(a["pose"][j]), 0)
            seq = timeline(
                events[valid],
                cfg,
                ticks=strike + 1,
                early_prepare=True,
                routes=routes[valid],
                **replay_revision_info(events, cfg),
                audit=audit,
                pose=pose,
            )
            native_ticks = strike + np.minimum(np.arange(66), 60) - 60
            expected = seq[np.clip(native_ticks, 0, strike)].copy()
            expected[native_ticks < 0] = 0
            expected[:, 6] -= np.float32(strike * 0.02)
            np.testing.assert_array_equal(expected, b["public"][j])
            visible_a, visible_b = a["public"][j], b["public"][j]
            drift = np.flatnonzero((visible_a != visible_b).any(axis=1))
            # Both frozen labels are immutable and equal across arms.
            np.testing.assert_array_equal(visible_a[:, 8:], visible_b[:, 8:])
            confirmed = []
            for tick, revision, decision, ix, prev, post, side, supported in audit:
                if tick < native_ticks[0]:
                    continue
                e = events[revision - 1]
                assert e[13] == 1
                if decision == "confirm":
                    np.testing.assert_array_equal(prev[3:6], post[3:6])
                    np.testing.assert_array_equal(prev[7:], post[7:])
                    confirmed.append(tick)
                p = dict(
                    attempt=int(a["attempt"][j]),
                    question=int(q),
                    pose=pose,
                    source_packet=revision,
                    valid_wire_revision=int(valid[:revision].sum()),
                    producer_ms=e[0] * 1000,
                    receiver_and_actor_ms=tick * 20,
                    decision=decision,
                    locked_hand=int(prev[8]),
                    locked_code=int(prev[10]),
                    suggested_hand=side,
                    original_bounds_speed_time_freeze_pass=int(supported),
                    predicted_y=e[6] - cfg["home_y"],
                    predicted_z=e[7] + cfg["table_z"],
                    predicted_absolute_hit_ms=e[4] * 1000,
                    pre_y=prev[1],
                    pre_z=prev[2],
                    pre_hit_ms=1000 * prev[6],
                    post_y=post[1],
                    post_z=post[2],
                    post_hit_ms=1000 * post[6],
                )
                for axis, v0, v1, vp in zip("xyz", prev[3:6], post[3:6], e[14:17]):
                    p.update(
                        {
                            f"pre_v{axis}": v0,
                            f"post_v{axis}": v1,
                            f"candidate_v{axis}": vp,
                        }
                    )
                packets.append(p)
            hit_a, hit_b = bool(a["touch"][j]), bool(b["touch"][j])
            leg_a, leg_b = bool(a["legal"][j]), bool(b["legal"][j])
            state_same = np.array_equal(a["history_state"][j], b["history_state"][j])
            if not confirmed:
                assert (
                    not len(drift) and state_same and (hit_a, leg_a) == (hit_b, leg_b)
                )
            info = dict(
                attempt=int(a["attempt"][j]),
                question=int(q),
                starting_pose=pose,
                action=int(a["code"][j]),
                encounter=int(any(x[0] >= native_ticks[0] for x in audit)),
                confirm_count=len(confirmed),
                changed_target=int(bool(len(drift))),
                first_confirm_ms=confirmed[0] * 20 if confirmed else "",
                first_actor_change_ms=int(native_ticks[drift[0]]) * 20
                if len(drift)
                else "",
                identical_physical_trace=int(state_same),
                true_crossing_ms=truth[0] * 1000,
                anchor_ms=strike * 20,
            )
            for key, arm, hit, leg in (("A", a, hit_a, leg_a), ("B", b, hit_b, leg_b)):
                info.update(
                    {
                        key + "_hit": int(hit),
                        key + "_legal": int(leg),
                        key + "_result": label(hit, leg),
                        key + "_first_touch_ms": int(
                            strike * 20 + round(arm["touch_time"][j] * 1000)
                        )
                        if hit
                        else "",
                        key + "_land_x": arm["xy"][j, 0] if hit else "",
                        key + "_land_y": arm["xy"][j, 1] if hit else "",
                    }
                )
            attempts.append(info)
    assert len(attempts) == len(set(r["question"] for r in attempts)) == 852
    flips = [r for r in attempts if r["A_legal"] != r["B_legal"]]
    summary = {}
    for which in ("hit", "legal"):
        pairs = [(r["A_" + which], r["B_" + which]) for r in attempts]
        summary[which] = dict(
            A=sum(a for a, b in pairs),
            B=sum(b for a, b in pairs),
            gained=sum(a < b for a, b in pairs),
            lost=sum(a > b for a, b in pairs),
        )
    summary.update(
        encounter=sum(r["encounter"] for r in attempts),
        confirmed=sum(r["confirm_count"] > 0 for r in attempts),
        changed=sum(r["changed_target"] for r in attempts),
        confirmations=sum(r["confirm_count"] for r in attempts),
        identical_trajectory=sum(r["identical_physical_trace"] for r in attempts),
    )
    out = root / "results"
    out.mkdir(exist_ok=True)
    for name, rows in (
        ("by_attempt", attempts),
        ("legal_flips", flips),
        ("opposite_packets", packets),
    ):
        save_csv(out / (name + ".csv"), rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("root", type=Path)
    analyze(p.parse_args().root)
