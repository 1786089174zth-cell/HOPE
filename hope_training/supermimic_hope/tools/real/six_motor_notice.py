"""Paired MuJoCo-Warp preparation-time trials for six strokes from three measured arm poses."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from supermimic_hope.core import mixed_six as six
from supermimic_hope.core.sim import WarpSim, SimCfg
from supermimic_hope.core.task import FourStrokeTask, TaskCfg, STRIKE_FRAME


@torch.no_grad()
def run(output, style_switch=False):
    dev = "cuda:0"
    n = 6 * 3 * 32
    sim = WarpSim(n, dev, SimCfg(), seed=17)
    cfg = TaskCfg(
        assets="assets/mixed_six_ft48",
        causal_stream_probability=0.4,
        planner_replay_split="train",
        minimum_lead=(0.5, 0.6, 0.86, 0.64, 0.86, 0.74),
        complete_lead=(0.58, 0.72, 0.86, 0.96, 0.86, 0.74),
        short_notice_probability=(0.0,) * 6,
    )
    task = FourStrokeTask(sim, cfg, seed=17)
    ids = torch.arange(n, device=dev)
    task.reset(ids)
    style, pose = ids % 6, ids // 6 % 3
    task.family[:] = style
    for i, pool in enumerate(task.teacher_pools):
        if i in (0, 1):
            near = pool[(task.q_pos[pool, 1] + 0.275).abs() < 0.08]
            if len(near):
                pool = near
        chosen = torch.randint(len(pool), (32,), generator=task.gen, device=dev)
        task.row[style == i] = pool[chosen[(ids[style == i] // 18)]]
    task.causal_active.zero_()
    task.hold.zero_()
    task.jit_pos.zero_()
    task.jit_vel.zero_()
    initial = task.hold_ref.repeat(n, 1)
    joints = [2, 13, 18, 22, 24, 26, 28, 30]
    refs = torch.stack((task.hold_ref, task.clip[0, 44], task.clip[1, 44]))
    initial[:, [13 + i for i in joints]] = refs[pose][:, [13 + i for i in joints]]
    anchors = refs[:, [13 + i for i in joints]].cpu().tolist()
    rows = []
    side_ready = six.side_preparation(task.clip, task.hold_ref) if style_switch else None
    for lead in (0.90, 0.80, 0.70, 0.60, 0.50, 0.44, 0.38, 0.32, 0.26, 0.20, 0.14):
        sim.set_state(ids, initial)
        steps = round(lead / task.dt)
        # Same physical start and strike time in every trial. Before a decision the arm
        # can stay ready; the balance controller sees exactly the same elapsed time.
        total = round(0.90 / task.dt)
        for tick in range(total):
            task.k.fill_(STRIKE_FRAME - total + tick + 1)
            ref = task._reference()[0]
            qdes = ref[:, 13:44] + sim.kd / sim.kp.clamp_min(1e-5) * ref[:, 44:]
            # Prepare legs and waist with a common FH/BH reference independent of the answer.
            neutral = (
                task.clip[0, STRIKE_FRAME - total + tick + 1, 13:44]
                + task.clip[1, STRIKE_FRAME - total + tick + 1, 13:44]
            ) * 0.5
            ready = neutral.expand(n, -1).clone()
            ready[:, joints] = initial[:, [13 + j for j in joints]]
            if style_switch and tick * task.dt >= .30:
                # The hand has a common preparation from 0.60 s out, independent of the eventual stroke.
                frame = STRIKE_FRAME - total + tick + 1
                prepared = side_ready[style % 2, frame]
                ready = prepared[:, 13:44] + sim.kd / sim.kp.clamp_min(1e-5) * prepared[:, 44:]
            weight = max(0.0, min(1.0, (tick + 1 - total + steps) / 4))
            qdes = torch.lerp(ready, qdes, weight)
            sim.step(qdes.clamp(task.soft_lo, task.soft_hi))
        state = sim.state()
        normal_sign = torch.where(style % 2 == 0, 1.0, -1.0)
        p, v, normal = task.racket(task.kin(state), normal_sign)
        upright = state[:, 2] > 0.6
        if lead == 0.90:
            full = p.clone(), v.clone(), normal.clone(), upright.clone()
        near = (p - full[0]).norm(dim=1) < 0.075
        ready = (
            near
            & ((v - full[1]).norm(dim=1) < 0.5)
            & ((normal * full[2]).sum(1) > 0.9659258)
            & upright
            & full[3]
        )
        for f in range(6):
            for a in range(3):
                group = (pose == a) & (style == f)
                rows.append(
                    [
                        f,
                        a,
                        lead,
                        int(group.sum()),
                        int((ready & group).sum()),
                        int((upright & group).sum()),
                        float(
                            (p[group] - task.q_pos[task.row[group]])
                            .norm(dim=1)
                            .median()
                        ),
                    ]
                )
    output.mkdir(parents=True, exist_ok=True)
    with (output / "motor_notice.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "style",
                "initial_pose",
                "lead_s",
                "trials",
                "matched_full_preparation",
                "upright",
                "median_target_distance_m",
            ]
        )
        writer.writerows(rows)
    # Select the shortest lead reaching 80% of the full-preview successes for this start and style.
    leads = []
    for pose_id in range(3):
        line = []
        for style_id in range(6):
            group = [r for r in rows if r[:2] == [style_id, pose_id]]
            reference = group[0][4]
            if reference == 0:
                raise ValueError(
                    "No upright full-preview reference for motor calibration"
                )
            line.append(min(r[2] for r in group if r[4] >= 0.8 * reference))
        leads.append(line)
    result = dict(pose_joints=joints, pose_anchors=anchors, pose_lock_lead_s=leads)
    (output / "motor_calibration.json").write_text(json.dumps(result, indent=2) + "\n")
    if style_switch:
        (output / "style_switch_leads.json").write_text(json.dumps(leads, indent=2) + "\n")
        return
    contract_path = six.ASSETS / "contract.json"
    contract = json.loads(contract_path.read_text())
    # Estimate uncertainty only on regular training launches. Give each flight one
    # vote per horizon, even if it produced more packets than other flights.
    errors = [[] for _ in contract["radius_m"]]
    with np.load(six.ARCHIVES / "train/packets.npz") as bank:
        offsets, packets, truth = bank["offsets"], bank["packets"], bank["truth"]
        for i in np.flatnonzero(bank["match"]):
            flight = packets[offsets[i] : offsets[i + 1]]
            arrival = (
                np.ceil(
                    (flight[:, 0] + contract["transport_s"] + contract["solve_s"])
                    / 0.02
                    - 1e-8
                )
                * 0.02
            )
            remaining = flight[:, 4] - arrival
            bins = np.searchsorted(contract["lead_upper_s"], remaining)
            for b, bucket in enumerate(errors):
                lateral = flight[
                    (bins == b)
                    & (flight[:, 13] == 1)
                    & (remaining > contract["freeze_s"]),
                    6,
                ]
                if len(lateral):
                    bucket.append(np.max(np.abs(lateral - truth[i, 2])))
    contract.update(
        result,
        style_lock_lead_s=leads[0],
        radius_m=[float(np.ceil(1000 * np.quantile(b, 0.9)) / 1000) for b in errors],
        flight_sha256={
            p.parent.name: six.sha(p)
            for p in sorted(six.ARCHIVES.glob("*/packets.npz"))
        },
    )
    contract_path.write_text(json.dumps(contract, indent=2) + "\n")
    print(leads)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--style-switch", action="store_true")
    args = parser.parse_args()
    run(args.output, args.style_switch)
