"""Compare the 65205 B and same-hand EMA replays saved by run_ema.py."""
import argparse
import csv
from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline

from supermimic_hope import a3


def minimum_gap_cm(model, data, batch, row):
    """Ball-to-racket mesh gap over the original scorer's 1 ms evaluation window."""
    state = batch["state"][row]
    pose = np.concatenate((state[:, :7], state[:, 13:44]), axis=1).astype(float)
    for prev, cur in zip(pose, pose[1:]):
        if prev[3:7] @ cur[3:7] < 0:
            cur[3:7] *= -1
    grid = np.arange(-74, 75) * .001  # score excludes its two derivative endpoints
    pose = CubicSpline(np.arange(-5, 6) * .02, pose, axis=0)(grid)
    pose[:, 3:7] /= np.linalg.norm(pose[:, 3:7], axis=1, keepdims=True)
    age = grid[:, None] - batch["offset"][row]
    vel = batch["vin"][row]
    spin = batch["spin"][row]
    acc = np.array([0., 0., -9.81]) - .12453915600992894 * np.linalg.norm(vel) * vel + .00379260504480258 * np.cross(spin, vel)
    ball_pos = batch["center"][row] + age * vel + .5 * age**2 * acc
    blade, ball = (model.geom(name).id for name in ("right_racket_collision", "gate3_ball_collision"))
    ball_q = model.jnt_qposadr[model.body_jntadr[model.geom_bodyid[ball]]]
    joints = [model.joint(name).qposadr.item() for name in a3.JOINTS]
    gap = np.inf
    for p, xyz in zip(pose, ball_pos):
        data.qpos[:] = model.qpos0
        data.qpos[:7], data.qpos[joints], data.qpos[ball_q:ball_q + 3] = p[:7], p[7:], xyz
        mujoco.mj_kinematics(model, data)
        gap = min(gap, mujoco.mj_geomDistance(model, data, ball, blade, 2., None))
    return 100 * gap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output_csv", type=Path)
    args = parser.parse_args()
    model = mujoco.MjModel.from_xml_path(str(a3.GATE3_XML))
    data = mujoco.MjData(model)
    reference = Path(__file__).resolve().parents[1] / "locked-opposite-two-packets/results/by_attempt.csv"
    with reference.open() as f:
        historical = list(csv.DictReader(f))
    result, affected = [], set()
    for path in sorted(args.baseline.glob("continuous-*.npz")):
        with np.load(path) as old, np.load(args.candidate / path.name) as new:
            for key in ("attempt", "row", "initial", "code", "family", "center", "vin", "spin", "offset"):
                np.testing.assert_array_equal(old[key], new[key])
            goal_changed = np.any(old["goal_world"] != new["goal_world"], axis=(1, 2))
            actor_goal_changed = np.any(old["obs_goal"] != new["obs_goal"], axis=(1, 2))
            history_changed = np.any(old["history_state"] != new["history_state"], axis=(1, 2))
            np.testing.assert_array_equal(goal_changed, actor_goal_changed)
            np.testing.assert_array_equal(goal_changed, history_changed)
            for j, q in enumerate(old["row"]):
                row = dict(attempt=int(old["attempt"][j]), question=int(q),
                           action=int(old["code"][j]), target_changed=int(goal_changed[j]),
                           robot_state_changed=int(history_changed[j]))
                for label, batch in (("B", old), ("candidate", new)):
                    row[label + "_hit"] = int(batch["touch"][j])
                    row[label + "_legal"] = int(batch["legal"][j])
                    row[label + "_min_gap_cm"] = round(minimum_gap_cm(model, data, batch, j), 3) if goal_changed[j] else ""
                if goal_changed[j]:
                    affected.add(int(q))
                    print(row)
                result.append(row)
    assert len(result) == len(historical) == len({r["question"] for r in result}) == 852
    for row, published in zip(result, historical):
        for key in ("attempt", "question", "action", "B_hit", "B_legal"):
            assert row[key] == int(published[key]), (row["question"], key)
    assert affected == {665477, 806444, 603233}, affected
    with args.output_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)


if __name__ == "__main__":
    main()
