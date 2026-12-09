"""Closed-loop FT48 teacher tracking at -60 ms, on 32 verified held-out rows per stroke."""
import argparse
import csv
import hashlib
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

pkg = Path(__file__).resolve().parents[4] / "hope_training/supermimic_hope"
sys.path[:0] = [str(pkg), str(pkg / "tools")]
from entry_replica import CpuSim
from evaluate import from_dict
from supermimic_hope import a3
from supermimic_hope.core.nets import Actor
from supermimic_hope.core.task import FourStrokeTask, STRIKE_FRAME
from supermimic_hope.core.trainer import TrainCfg


class Sim(CpuSim):
    @property
    def qpos(self):
        return torch.as_tensor(np.stack([d.qpos for d in self.data]), dtype=torch.float32)


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def measure(checkpoint):
    state = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
    cfg = from_dict(TrainCfg, state["config"])
    tc = cfg.task
    tc.planner_replay_split = "heldout"
    tc.stand_probability = 1.
    tc.ft48_angle_and_action = True  # construct the same reference scorer for all actors
    n = 32
    torch.manual_seed(17)
    rng = np.random.default_rng(17)
    sim = Sim(n, "cpu", contact="training", friction=np.mean(cfg.sim.friction), handoff=0,
              overrides={"cone": cfg.sim.cone, "impratio": cfg.sim.impratio})
    sim.cfg, sim.qids = cfg.sim, torch.tensor(sim.ix["qpos"])
    m = sim.model
    hand = m.body("left_wrist_yaw_Link").id
    m.body_inertia[hand] *= cfg.sim.left_hand_mass / m.body_mass[hand] * (
        cfg.sim.left_hand_com_x / m.body_ipos[hand, 0]) ** 2
    m.body_mass[hand], m.body_ipos[hand, 0] = cfg.sim.left_hand_mass, cfg.sim.left_hand_com_x
    mujoco.mj_setConst(m, sim.data[0])
    task = FourStrokeTask(sim, tc, seed=17)
    actor = Actor(cfg.frames, cfg.actor_hidden, task.active, architecture=cfg.actor_architecture)
    actor.load_state_dict(state["actor_ema"], strict=True)
    actor.eval()
    rows = []
    for family in range(6):
        pool = torch.where((task.q_family[:task.professor_count] == family)
                           & (task.teacher_pairs[:task.professor_count, family] != 0))[0]
        row = torch.from_numpy(rng.choice(pool.numpy(), n, replace=False))
        ids = torch.arange(n)
        task.reset(ids)
        initial = sim.state().clone()
        sim.set_state(ids, initial)
        task.row[:] = row
        task.family.fill_(family)
        task.causal_active.zero_()
        task.entry.fill_(-1)
        task.jit_pos.zero_()
        task.jit_vel.zero_()
        task.hold.zero_()
        task.notice[:] = task.q_lead[row]
        task.short[:] = (task.notice >= tc.short_notice_min_s) & (task.notice < task.T[family])
        task.rush[:] = task.notice < tc.short_notice_min_s
        prev = torch.zeros_like(task.q0)
        qprev = task.q0.clone()
        history = None
        for tick in range(STRIKE_FRAME - 3 + 1):
            task.k.fill_(tick)
            task._tape = None
            tape, actual = task.tape(), sim.state()
            if tick == STRIKE_FRAME - 3:
                assert (tape["fixed_ft48"] * tape["stroke_reference"]).all()
                assert torch.allclose(tape["tts"], torch.full((n,), .060))
                ref = tape["ref"]
                cols = task.stroke_joints
                load = task.stroke_load(*task.reference_bodies(ref)[:2]) / task.policy_kp[cols]
                target = ref[:, 13 + cols] + task.action_lead * ref[:, 44 + cols] + load
                raw = task.default_q[cols] + task.scale[cols] * prev[:, cols]
                errors = dict(motor_deg=raw - target,
                              waist_deg=actual[:, 13 + task.waist_joints] - ref[:, 13 + task.waist_joints],
                              arm_deg=actual[:, 13 + task.arm] - ref[:, 13 + task.arm],
                              arm_rate_rad_s=actual[:, 44 + task.arm] - ref[:, 44 + task.arm])
                values = {k: v.square().mean(-1).sqrt() for k, v in errors.items()}
                for i, raw_id in enumerate(task.raw_bank_rows[row]):
                    record = dict(row=int(raw_id), family=family, initial=digest(initial[i]), target=digest(target[i]))
                    for k, v in values.items():
                        record[k] = float(torch.rad2deg(v[i]) if k.endswith("_deg") else v[i])
                    for j, idx in enumerate(cols.tolist()):
                        joint = a3.JOINTS[idx]
                        record[joint + "_motor_deg"] = float(torch.rad2deg((raw-target)[i, j].abs()))
                        record[joint + "_pose_deg"] = float(torch.rad2deg(
                            (actual[i, 13+idx] - ref[i, 13+idx]).abs()))
                    rows.append(record)
                break
            obs = task.frame(actual, prev, tape, noise=False)
            history = (obs[:, None].repeat(1, cfg.frames, 1) if history is None
                       else torch.cat((history[:, 1:], obs[:, None]), 1))
            prev = actor(history)
            cmd = task.qdes(prev)
            for data, control in zip(sim.data, torch.where(task.delay[:, None], qprev, cmd).numpy()):
                data.ctrl[:] = control
                mujoco.mj_step(m, data, nstep=sim.substeps)
            qprev = cmd
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = measure(args.checkpoint)
    with args.csv.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
