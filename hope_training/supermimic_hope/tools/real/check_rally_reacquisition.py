"""Compare two --events replay executables on one continuously integrated, labelled rally."""

import argparse
import csv
import io
import json
import subprocess
from pathlib import Path

import numpy as np

from causal_bank import replay_command


def rally(seed=17, count=24):
    rng = np.random.default_rng(seed)
    hz, gravity, restitution = 3000, 9.81, 0.88
    near, far = -0.08, 2.82
    position = np.array([far, -0.78, 0.32])
    velocity = np.zeros(3)
    camera, truth, events = [], [], []
    direction, stroke, ball = "empty", 0, 1
    next_feed = 0.25
    launch = 0.0

    # Contact planes represent the two rackets. Only the contact impulse changes
    # velocity. A separate ball comes from the feeder after the previous one is caught.
    def play(inward):
        nonlocal direction, stroke, launch
        if inward:
            stroke += 1
            launch = now
        direction = "incoming" if inward else "outgoing"
        duration = (0.65, 0.69, 0.67, 0.63)[stroke % 4]
        target = near if inward else far
        bounce = 0.67 * duration
        velocity[:] = [
            (target - position[0]) / duration,
            (-0.78 + 0.09 * np.sin(stroke) - position[1]) / duration,
            (0.02 - position[2]) / bounce + 0.5 * gravity * bounce,
        ]
        events.append((now, "opponent_hit" if inward else "robot_hit", stroke, ball))

    for k in range(hz * 55):
        now = k / hz
        if direction == "empty" and now >= next_feed:
            if stroke == count:
                break
            if stroke:
                ball += 1
            # The next ball waits at the feeder while the previous ball leaves play.
            position[:] = [far, -0.78, 0.32]
            play(True)
        if direction != "empty":
            previous_x = position[0]
            dt = 1 / hz
            position += velocity * dt
            position[2] -= 0.5 * gravity * dt * dt
            velocity[2] -= gravity * dt
            if position[2] < 0.02 and 0 <= position[0] <= 2.74 and velocity[2] < 0:
                position[2] = 0.04 - position[2]
                velocity[2] *= -restitution
                events.append((now, "table_bounce", stroke, ball))
            if (previous_x - 1.37) * (position[0] - 1.37) < 0:
                assert position[2] > 0.1525 + 0.02, (stroke, position)
            if direction == "incoming" and position[0] <= near:
                play(False)
            elif direction == "outgoing" and position[0] >= far:
                if stroke in (10, 12, 14, 16, 18, 20, 22, count):
                    direction = "empty"
                    events.append((now, "opponent_catch", stroke, ball))
                    next_feed = now + (0.75 if stroke == count else 0.05)
                else:
                    play(True)
        age = now - launch
        hidden = direction == "empty" or (
            direction == "incoming"
            and (
                (stroke == 1 and position[0] > 1.32)
                or (stroke % 6 == 3 and 0.250 <= age < 0.340)
                or (stroke % 6 == 5 and 0.180 <= age < 0.460)
            )
        )
        if (
            k % 3 == 0
        ):  # wall timer at 1 kHz; observations on native 300 Hz camera ticks below
            camera.append((now, np.nan, np.nan, np.nan))
        if k % 10 == 0:
            xyz = np.full(3, np.nan) if hidden else position + rng.normal(0, 0.001, 3)
            camera.append((now, *xyz))
            truth.append(
                (now, stroke, ball, direction, *position, int(not hidden), *xyz)
            )
    assert stroke == count
    return np.asarray(camera, dtype="<f8"), truth, events


def double_feed(seed=17):
    """Three pairs of independent airborne balls. The receiver catches each one."""
    rng = np.random.default_rng(seed)
    launches = np.array([1.0, 1.55, 3.5, 4.15, 6.0, 6.78])
    duration, bounce, h0, gravity = 0.66, 0.44, 0.32, 9.81
    vz0 = (0.02 - h0) / bounce + 0.5 * gravity * bounce
    vz1 = 0.88 * (gravity * bounce - vz0)
    events = sorted(
        (t + offset, kind, i, i)
        for i, t in enumerate(launches, 1)
        for offset, kind in [
            (0, "opponent_hit"),
            (bounce, "table_bounce"),
            (duration, "robot_catch"),
        ]
    )
    camera, truth = [], []
    for tick in range(8 * 3000):
        now = tick / 3000
        if tick % 3 == 0:
            camera.append((now, np.nan, np.nan, np.nan))
        if tick % 10:
            continue
        ages = now - launches
        active = np.flatnonzero((ages >= 0) & (ages < duration))
        # The camera publishes one tracked object. Both ballistic clocks run during overlap.
        # Keep the nearer ball until the receiver catches it, then expose the next one.
        if len(active):
            i = int(active[0])
            age = ages[i]
            z = (
                h0 + vz0 * age - 0.5 * gravity * age**2
                if age < bounce
                else 0.02 + vz1 * (age - bounce) - 0.5 * gravity * (age - bounce) ** 2
            )
            pos = np.array([2.82 - 2.9 * age / duration, -0.78 + 0.03 * (i % 2), z])
            xyz = pos + rng.normal(0, 0.001, 3)
            truth.append((now, i + 1, i + 1, "incoming", *pos, 1, *xyz))
        else:
            xyz = np.full(3, np.nan)
            truth.append((now, 0, 0, "empty", *xyz, 0, *xyz))
        camera.append((now, *xyz))
    return np.asarray(camera, dtype="<f8"), truth, events


def write(path, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("old", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument(
        "--double-feed",
        action="store_true",
        help="Catch each incoming ball without an outgoing leg",
    )
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    camera, truth, events = double_feed() if args.double_feed else rally()
    fields = (
        "time",
        "stroke",
        "ball",
        "leg",
        "x",
        "y",
        "z",
        "seen",
        "camera_x",
        "camera_y",
        "camera_z",
    )
    frames = [dict(zip(fields, row)) for row in truth]
    write(args.out / "rally_frames.csv", frames)
    ground = [
        dict(time=t, event=kind, stroke=turn, ball=b) for t, kind, turn, b in events
    ]
    write(args.out / "rally_truth.csv", ground)
    clocks = [r["time"] for r in frames]
    summary = {}
    for label, binary in [("old", args.old), ("new", args.new)]:
        proc = subprocess.run(
            [*replay_command(binary.resolve(), "first-valid-ft48-spin"), "--events"],
            input=camera.tobytes(),
            capture_output=True,
            check=True,
        )
        starts = {r["stroke"]: 0 for r in ground if r["event"] == "opponent_hit"}
        first_valid = set()
        false = 0
        matched = {}
        timeline = []
        for row in csv.DictReader(io.StringIO(proc.stderr.decode())):
            t = float(row["time"])
            idx = np.searchsorted(clocks, t + 1e-8, side="right") - 1
            fr = frames[idx]
            kind = row["event"]
            epoch = int(row["epoch"])
            if kind == "start":
                if fr["leg"] == "incoming":
                    starts[fr["stroke"]] += 1
                    matched[epoch] = fr["stroke"]
                else:
                    false += 1
            if kind == "valid_packet":
                kind = "revision" if epoch in first_valid else "first_packet"
                first_valid.add(epoch)
            timeline.append(
                dict(
                    time=t,
                    event=kind,
                    epoch=epoch,
                    revision=int(row["revision"]),
                    true_stroke=fr["stroke"],
                    physical_ball=fr["ball"],
                    leg=fr["leg"],
                    epoch_matched_stroke=matched.get(epoch, ""),
                )
            )
        write(args.out / f"rally_{label}_events.csv", timeline)
        summary[label] = dict(
            real=len(starts),
            identified=sum(v > 0 for v in starts.values()),
            missed=[i for i, v in starts.items() if not v],
            duplicate_starts=sum(max(0, n - 1) for n in starts.values()),
            false_starts=false,
            strokes_with_valid_packet=len(
                {matched[e] for e in first_valid if e in matched}
            ),
            revisions=sum(r["event"] == "revision" for r in timeline),
        )
    (args.out / "rally_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    candidate = summary["new"]
    if (
        candidate["missed"]
        or candidate["duplicate_starts"]
        or candidate["false_starts"]
        or candidate["strokes_with_valid_packet"] != candidate["real"]
    ):
        raise SystemExit(
            "Candidate missed, repeated, or falsely started a flight; inspect the event CSV."
        )


if __name__ == "__main__":
    main()
