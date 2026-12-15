"""Compare a shorter load and #3 arm approach to #5 on the same train-only IK rows."""

import json

import numpy as np
import torch
from supermimic_hope.core import mixed_six as six
from supermimic_hope.core.professor_timing import _fade, design
from supermimic_hope.core.task import FAMILIES, _envelope


def probe():
    clips = []
    for name in six.NAMES:
        folder = six.BASE if name in FAMILIES else six.ASSETS
        with np.load(folder / (name + ".npz")) as src:
            clips.append(
                np.column_stack(
                    (
                        src["body_pos_w"][:, 0],
                        src["body_quat_w"][:, 0],
                        src["body_lin_vel_w"][:, 0],
                        src["body_ang_vel_w"][:, 0],
                        src["joint_pos"],
                        src["joint_vel"],
                    )
                )
            )
    shaped, weights = design(np.stack(clips))
    weights[55:66] = torch.stack(_envelope(torch.arange(-5, 6) * 0.02, 0.5), 1).numpy()
    t = (np.arange(140) - 60) * 0.02
    # Ease toward the original contact stencil on both sides of impact.
    up, du = _fade(t, -0.30, -0.10)
    down, dd = _fade(t, 0.10, 0.40)
    w, rate = (1 - up + down)[:, None], (dd - du)[:, None]
    candidate = shaped[4].copy()
    joints = np.array([2, 5, 8, 13, 18, 22, 24, 26, 28, 30])
    legs = np.array([0, 1, 3, 4, 6, 7, 9, 10, 14, 15, 19, 20])
    for ids, amount in ((joints, 1.0), (legs, 0.35)):
        delta = shaped[2][:, 13 + ids] - shaped[4][:, 13 + ids]
        candidate[:, 13 + ids] += amount * w * delta
        candidate[:, 44 + ids] += amount * (
            rate * delta + w * (shaped[2][:, 44 + ids] - shaped[4][:, 44 + ids])
        )
    np.testing.assert_allclose(shaped[4][55:66], candidate[55:66], atol=1e-7)
    for group, ids in (("arm/waist", joints), ("legs", legs)):
        delta = candidate[:, 13 + ids] - shaped[4][:, 13 + ids]
        print(group, "peak change in rad", np.max(abs(delta)), "rms change", np.sqrt(np.mean(delta**2)))
    bank = json.loads((six.ASSETS / "v12_bank.json").read_text())
    teachers = []
    for name in bank["files"]:
        with np.load(six.ASSETS / name) as data:
            ix, f = np.where(data["available"])
            train = (data["parent"][ix] * 2654435761 % 2**32) % 5 != 0
            teachers.append(data["params"][train & (f == 4)])
    teachers = np.concatenate(teachers)
    print("Teachers", len(teachers))
    for name, ref in [("V10", shaped[4]), ("lighter", candidate)]:
        values = []
        for i in range(0, len(teachers), 512):
            prm = teachers[i : i + 512]
            v = np.broadcast_to(ref[None, 35:110, 44:], (len(prm), 75, 31)).copy()
            v[:, :, joints] += weights[None, 35:110, 2:3] * prm[:, None, :10]
            v[:, :, joints[3:]] += weights[None, 35:110, 3:4] * prm[:, None, 10:]
            values.append(
                np.column_stack(
                    [
                        np.max(abs(np.diff(part, n=k, axis=1)) / 0.02**k, axis=(1, 2))
                        for part in (v, v[:, :21], v[:, 30:])
                        for k in (0, 1, 2)
                    ]
                )
            )
        stats = np.concatenate(values)
        print(
            name,
            "speed, acceleration, jerk P95 [entire, before -100ms, after +100ms]",
            np.percentile(stats, 95, axis=0),
            "maximum",
            stats.max(axis=0),
        )


if __name__ == "__main__":
    probe()
