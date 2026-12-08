"""Replay the frozen EMA on disjoint table-tennis questions and score the MuJoCo racket mesh."""

import csv
import json
import sys
from pathlib import Path
import numpy as np
import torch
import mujoco

import os
import argparse
import hashlib

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("repo", type=Path)
parser.add_argument("checkpoint", type=Path)
parser.add_argument("out", type=Path)
args = parser.parse_args()
pkg = args.repo.resolve() / "hope_training/supermimic_hope"
checkpoint = args.checkpoint.resolve()
args.out.mkdir(parents=True, exist_ok=False)
os.chdir(args.out)
sys.path[:0] = [
    str(pkg),
    str(pkg / "tools"),
    str(pkg / "tools/real"),
    str(pkg / "tools/supergate"),
]
from entry_replica import CpuSim
import check_window_landing as scoring
from check_window_landing import score


class ReplaySim(CpuSim):
    @property
    def qpos(self):
        return torch.as_tensor(
            np.stack([d.qpos for d in self.data]), dtype=torch.float32
        )


from evaluate import from_dict
from supermimic_hope.core.trainer import TrainCfg, FourStrokeTask
from supermimic_hope.core.nets import Actor
from supermimic_hope.core.task import STRIKE_FRAME
from supermimic_hope.core import mixed_six

iteration = 65205
assert not os.environ.get("CUDA_VISIBLE_DEVICES") and os.nice(0) >= 10
assert not torch.cuda.is_initialized()
torch.set_num_interop_threads(1)


@torch.inference_mode()
def run(checkpoint):
    seed, n = 17, 48
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = from_dict(TrainCfg, payload["config"])
    assert payload["iteration"] == iteration
    cfg.task.planner_replay_split = "heldout"
    cfg.task.stand_probability = cfg.task.causal_stream_probability = 1.0
    torch.manual_seed(seed)
    sim = ReplaySim(
        n,
        "cpu",
        contact="training",
        friction=np.mean(cfg.sim.friction),
        handoff=0,
        overrides={"cone": cfg.sim.cone, "impratio": cfg.sim.impratio},
    )
    sim.cfg = cfg.sim
    sim.qids = torch.tensor(sim.ix["qpos"])
    m = sim.model
    hand = m.body("left_wrist_yaw_Link").id
    m.body_inertia[hand] *= (cfg.sim.left_hand_mass / m.body_mass[hand]) * (
        cfg.sim.left_hand_com_x / m.body_ipos[hand, 0]
    ) ** 2
    m.body_mass[hand], m.body_ipos[hand, 0] = (
        cfg.sim.left_hand_mass,
        cfg.sim.left_hand_com_x,
    )
    mujoco.mj_setConst(m, sim.data[0])
    task = FourStrokeTask(sim, cfg.task, seed=seed)
    assert mixed_six.ROOT == pkg.parents[1], (mixed_six.ROOT, pkg)
    print(
        "loaded",
        mixed_six.ROOT,
        mixed_six.sha(mixed_six.ARCHIVES / "heldout/packets.npz"),
        flush=True,
    )
    actor = Actor(
        cfg.frames, cfg.actor_hidden, task.active, architecture=cfg.actor_architecture
    )
    assert payload["config"]["run_name"] == "hope-six-expanded-s17-100k-2NCIIb"
    assert all(
        torch.isfinite(v).all()
        for v in payload["actor_ema"].values()
        if v.is_floating_point()
    )
    actor.load_state_dict(payload["actor_ema"], strict=True)
    del payload
    actor.eval()
    rng = np.random.default_rng(seed)
    causal = task.causal
    traces = rng.permutation(len(causal.raw_rows))
    assert len(traces) == 852 and len(np.unique(causal.raw_rows)) == 852
    ids = torch.arange(n)
    results = []
    for start in range(0, len(traces), n):
        size = min(n, len(traces) - start)
        trace = torch.from_numpy(np.resize(traces[start : start + n], n))
        task.reset(ids)
        initial = sim.state().clone()
        suite = "continuous"
        sim.set_state(ids, initial)
        row = causal.rows[trace]
        task.causal_active.fill_(True)
        task.causal_id[:] = trace
        task.causal_pose.fill_(-1)
        task.row[:] = row
        task.family[:] = task.q_family[row]
        task.notice[:] = causal.start[trace]
        task.jit_pos.zero_()
        task.jit_pos[:] = causal.intercept[trace] - task.q_pos[row]
        task.jit_vel.zero_()
        task.entry.fill_(-1)
        task.ball_outcomes.zero_()
        prev = torch.zeros_like(task.q0)
        qprev = task.q0.clone()
        history = None
        actor_goal = []
        goal_world = []
        poses = []
        states = []
        public = []
        for tick in range(STRIKE_FRAME + 6):
            task.k.fill_(tick)
            task.hold[:] = 0
            task._tape = None
            state = sim.state()
            poses.append(state[:size].numpy().copy())
            if tick >= STRIKE_FRAME - 5:
                states.append(state.numpy())
            tape = task.tape()
            public.append(task._causal_tick()[:size].numpy().copy())
            obs = task.frame(state, prev, tape, noise=False)
            actor_goal.append(obs[:size, 103:110].numpy().copy())
            goal_world.append(
                torch.cat(
                    (tape["obs_tpos"], tape["obs_tvel"], tape["obs_tts"][:, None]),
                    dim=1,
                )[:size]
                .numpy()
                .copy()
            )
            history = (
                obs[:, None].repeat(1, cfg.frames, 1)
                if history is None
                else torch.cat((history[:, 1:], obs[:, None]), 1)
            )
            prev = actor(history)
            cmd = task.qdes(prev)
            control = torch.where(task.delay[:, None], qprev, cmd).numpy()
            for d, u in zip(sim.data, control):
                d.ctrl[:] = u
                mujoco.mj_step(m, d, nstep=sim.substeps)
            qprev = cmd
        states = np.stack(states, axis=1)[:size]
        assert np.isfinite(states).all()
        family = task._reference_family()[:size].numpy()
        center = causal.intercept[trace]
        incoming = causal.incoming[trace]
        offset = causal.contact_offset[trace].numpy()
        mesh = dict(
            touch=np.zeros((size, 1), bool), touch_time=np.full((size, 1), np.nan)
        )
        flight = {}
        native_fly = scoring.fly

        def record_flight(point, velocity, spin, net_x, table_y):
            xy, legal = native_fly(point, velocity, spin, net_x, table_y)
            for name, values in (
                ("point", point),
                ("out_velocity", velocity),
                ("out_spin", spin),
                ("xy", xy),
            ):
                dense = np.full((size, values.shape[1]), np.nan)
                dense[mesh["touch"][:, 0]] = values
                flight[name] = dense
            return xy, legal

        scoring.fly = record_flight
        score(
            np.arange(-5, 6) * task.dt,
            states,
            family,
            center[:size].numpy(),
            incoming[:size, :3].numpy(),
            incoming[:size, 3:].numpy(),
            np.array([0.0]),
            1.95,
            mesh_result=mesh,
            arrival_offset=offset[:size],
            table_y=-0.34,
        )
        scoring.fly = native_fly
        np.savez_compressed(
            f"{suite}-{start:03d}.npz",
            initial=initial[:size].numpy(),
            public=np.stack(public, axis=1),
            obs_goal=np.stack(actor_goal, axis=1),
            goal_world=np.stack(goal_world, axis=1),
            attempt=np.arange(start + 1, start + size + 1),
            history_state=np.stack(poses, axis=1),
            pose=task.causal_pose[:size].numpy(),
            state=states,
            **flight,
            code=tape["hand_locked"][:size].numpy(),
            family=family,
            center=center[:size].numpy(),
            vin=incoming[:size, :3].numpy(),
            spin=incoming[:size, 3:].numpy(),
            offset=offset[:size],
            lead=task.notice[:size].numpy(),
            row=task.raw_bank_rows[row[:size]],
            **{key: value[:, 0] for key, value in mesh.items()},
        )
        for j in range(size):
            results.append(
                dict(
                    suite=suite,
                    row=int(task.raw_bank_rows[row[j]]),
                    code=int(tape["hand_locked"][j]),
                    contact=int(mesh["touch"][j, 0]),
                    legal=int(mesh["legal"][j, 0]),
                )
            )
        print(start + size, "/ 852 per suite", flush=True)
    return results


frozen = checkpoint


def sha(file):
    h = hashlib.sha256()
    with file.open("rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


digest = sha(frozen)
assert digest == "164d6aebdea6603273d7c18db48a7d3049744163865b3c8c729200e3963d3281"
rows = run(frozen)
with open("by_question.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
report = dict(
    checkpoint=str(checkpoint),
    iteration=iteration,
    actor="actor_ema",
    seed=17,
    sha256=digest,
    physics="nominal native MuJoCo",
    scorer="check_window_landing.score (1 ms mesh)",
    suites={},
)
for suite in ("continuous",):
    group = [r for r in rows if r["suite"] == suite]
    assert len({r["row"] for r in group}) == len(group) == 852
    assert all(r["legal"] <= r["contact"] for r in group)
    report["suites"][suite] = dict(
        attempts=len(group),
        contacts=sum(r["contact"] for r in group),
        legal_returns=sum(r["legal"] for r in group),
    )
Path("summary.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
