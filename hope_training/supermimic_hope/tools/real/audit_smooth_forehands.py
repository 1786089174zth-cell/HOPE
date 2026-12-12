"""Compare matched six-stroke forehand references with CPU MuJoCo PD tracking, without an actor."""
import argparse
import csv
import json
from pathlib import Path

import mujoco
from mujoco import rollout
import numpy as np
import torch

from audit_adaptive import Probe, TrainCfg, FourStrokeTask, from_dict, STRIKE_FRAME
from supermimic_hope.core import mixed_six


@torch.inference_mode()
def compare(recipe, samples, scan, seed, unbounded, notice):
    cfg = from_dict(TrainCfg, json.loads(recipe.read_text()))
    torch.manual_seed(seed)
    n = samples*2
    if cfg.task.professor_timing:
        raise ValueError("This sweep assumes V9 blends. Use audit_shared_contact.py for standing timing")
    sim = Probe(n, "cpu", contact="training", friction=float(np.mean(cfg.sim.friction)), handoff=0,
                overrides={"cone": cfg.sim.cone, "impratio": cfg.sim.impratio})
    sim.cfg = cfg.sim
    sim.qids = torch.tensor(sim.ix["qpos"])
    task = FourStrokeTask(sim, cfg.task, seed=seed)
    ids = torch.arange(n)
    task.reset(ids)
    task.hold.zero_()
    task.entry.fill_(-1)
    task.jit_pos.zero_()
    task.jit_vel.zero_()
    task.causal_active.zero_()
    task.direct.zero_()
    task.free.zero_()
    task.family[:] = 2 + 2*(ids//samples)
    assert cfg.task.smooth_forehands
    pools = [task.teacher_pools[i] for i in (2, 4)]
    task.row[:] = torch.cat([p[torch.randperm(len(p))[:samples]] for p in pools])
    m = sim.model
    initial = np.zeros((n, 1 + m.nq + m.nv))
    initial[:, 1:8] = task.hold_ref[:7]
    initial[:, 1+sim.ix["qpos"]] = task.hold_ref[13:44]
    gains = torch.tensor(sim.kd/sim.kp, dtype=torch.float32)
    data = sim.data[:min(n, 6)]
    original = task.original_clip
    choices = [("v6", None), ("v7", None)]
    if scan:
        choices.extend((f"yaw{angle}", (angle, angle)) for angle in
                       (0., -.02, -.04, -.06, -.08, -.10, -.12, -.14))
    shared = cfg.task.shared_forehands
    if shared and (not notice or unbounded or scan):
        raise ValueError("Shared comparison requires --notice without --scan or --unbounded")
    if shared:
        anchors = json.loads((mixed_six.ARCHIVES/"motor_calibration.json").read_text())
        joints = np.array(anchors["pose_joints"])
        choices = [("v6", None), ("v8", None), ("v9", None)]
    rows = []
    for pose, (label, yaw) in ((i, item) for i in range(3 if shared else 1) for item in choices):
        task.cfg.shared_forehands = label == "v9"
        if shared:
            initial[:, 1+sim.ix["qpos"][joints]] = anchors["pose_anchors"][pose]
        task.clip.copy_(original)
        if label in ("v7", "v8", "v9"):
            mixed_six.shape_forehands(task.clip, task.hold_ref)
        elif yaw is not None:
            mixed_six.shape_forehands(task.clip, task.hold_ref, yaw)
        steps = (11, 13, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 30, 32, 34, 35, 37, 40, 45)
        if shared:
            steps = (45,) if label == "v6" else (17, 18, 19, 20, 21, 22, 23)
        for ticks in steps:
            task.notice.fill_(.50 if unbounded or scan else ticks*task.dt)
            refs = []
            for frame in range(STRIKE_FRAME-ticks+1, STRIKE_FRAME+1):
                task.k.fill_(frame)
                refs.append(task._reference()[0])
            ref = torch.stack(refs, 1)
            if label == "v6":
                stencil = ref[:, -6:].clone()
            torch.testing.assert_close(ref[:, -6:], stencil, rtol=0, atol=0)
            qdes = (ref[:, :, 13:44] + gains*ref[:, :, 44:]).clamp(task.soft_lo, task.soft_hi)
            # Include the start transition in smoothness measurements. Identical 80 ms handoff.
            weight = (torch.arange(1, ticks+1)/4).clamp_max(1)[None, :, None]
            cmd = torch.lerp(task.hold_ref[13:44], qdes[:, -ticks:], weight)
            if notice:
                # Same 900 ms trial length as six_motor_notice.py. The balance
                # commands before the announcement cannot depend on the answer.
                ready = original[:2, STRIKE_FRAME-44:STRIKE_FRAME+1, 13:44].mean(0)
                ready[:, task.stroke_joints] = task.hold_ref[13+task.stroke_joints]
                if shared:
                    ready[:, joints] = torch.tensor(anchors["pose_anchors"][pose])
                swing = torch.lerp(ready[-ticks:], qdes[:, -ticks:], weight)
                cmd = torch.cat((ready[:45-ticks].expand(n, -1, -1), swing), 1)
            ctrl = np.repeat(cmd.numpy().astype(float), sim.substeps, axis=1)
            states, _ = rollout.rollout(m, data, initial, ctrl)
            assert np.isfinite(states).all() and (np.diff(states[:, :, 0], axis=1) > 0).all()
            st = torch.tensor(states[:, -1], dtype=torch.float32)
            s = torch.cat((st[:, 1:8], st[:, 1+m.nq:7+m.nq], st[:, 1+sim.ix["qpos"]],
                           st[:, 1+m.nq+sim.ix["dof"]]), 1)
            pos, vel, normal = task.racket(task.kin(s), torch.ones(n))
            target = task.q_vel[task.row]
            face = torch.nn.functional.normalize(target, dim=1)
            err = torch.rad2deg((face*normal).sum(1).clamp(-1, 1).acos())
            distance = (pos-task.q_pos[task.row]).norm(dim=1)*100
            dv = (vel-target).norm(dim=1)
            speeds = states[:, sim.substeps-1::sim.substeps, 1+m.nq+sim.ix["dof"][task.stroke_joints.numpy()]]
            accel = np.diff(speeds, axis=1, prepend=0.)/task.dt
            jerk = np.diff(accel, axis=1, prepend=0.)/task.dt
            if notice and ticks == 45 and label == "v6":
                full = pos, vel, normal, s[:, 2]
            for i in range(n):
                rows.append(dict(version=label, pose=pose, stroke=int(task.family[i])+1, lead_ms=ticks*20,
                    raw=int(task.raw_bank_rows[int(task.row[i])]), face_deg=float(err[i]),
                    distance_cm=float(distance[i]), velocity_error=float(dv[i]),
                    peak_speed=float(abs(speeds[i]).max()), rms_jerk=float(np.sqrt(np.mean(jerk[i]**2))),
                    min_z=float(states[i,:,3].min())))
                if notice:
                    rows[-1]["state"] = (i, pos[i], vel[i], normal[i], s[i, 2])
        if notice:
            for r in rows:
                if "state" in r:
                    i, p, v, axis, z = r.pop("state")
                    r["dp"] = float((p-full[0][i]).norm())
                    r["dv"] = float((v-full[1][i]).norm())
                    r["dn"] = float(torch.rad2deg((axis @ full[2][i]).clamp(-1., 1.).acos()))
                    r["matches_full"] = int((p-full[0][i]).norm() < .075 and (v-full[1][i]).norm() < .5
                                            and axis @ full[2][i] > .9659258 and min(z, full[3][i]) > .6)
        for f in (3, 5):
            group = [r for r in rows if r["version"] == label and r["pose"] == pose and r["stroke"] == f]
            if shared:
                print(label, pose, f, "pass counts by lead (ms)",
                      {t*20: sum(r["matches_full"] for r in group if r["lead_ms"] == t*20)
                       for t in steps}, flush=True)
            print(label, pose, f, *(round(np.median([r[k] for r in group]), 3) for k in
                ("face_deg", "distance_cm", "velocity_error", "peak_speed", "rms_jerk", "min_z")), flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--scan", action="store_true")
    parser.add_argument("--unbounded", action="store_true", help="Evaluate the new motion outside its selected window")
    parser.add_argument("--notice", action="store_true", help="Use 900 ms equal-duration trials with neutral balance")
    args = parser.parse_args()
    result = compare(args.recipe, args.samples, args.scan, args.seed, args.unbounded, args.notice)
    with args.output.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
