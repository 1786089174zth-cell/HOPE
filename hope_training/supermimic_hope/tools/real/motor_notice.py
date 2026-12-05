"""Paired notice sweep of the frozen actor on original four-stroke questions, from the same standing poses."""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import train  # sets up the pinned runtime
import torch
from evaluate import from_dict
from supermimic_hope.core.nets import Actor
from supermimic_hope.core.trainer import FourStrokeTask, TrainCfg, WarpSim
from supermimic_hope.core.task import IDLE_TTS, STRIKE_FRAME


@torch.no_grad()
def run(args):
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = from_dict(TrainCfg, payload["config"])
    dev = cfg.device
    sim = WarpSim(args.worlds, dev, cfg.sim, seed=args.seed)
    cfg.task.stand_probability = 1.0
    task = FourStrokeTask(sim, cfg.task, seed=args.seed)
    actor = Actor(cfg.frames, cfg.actor_hidden, task.active, architecture=cfg.actor_architecture).to(dev)
    actor.load_state_dict(payload["actor_ema"])
    del payload
    ids = torch.arange(args.worlds, device=dev)
    results = []
    for batch in range(args.batches):
        task.reset(ids)
        if args.boundary:
            # Near the bank decision boundary only the two standing clips apply.
            task.family[:] = ids % 2
            pools = [
                torch.where(
                    (task.q_family == f) & ((task.q_pos[:, 1] - cfg.task.side_bounds[1]).abs() <= 0.08)
                )[0]
                for f in (0, 1)
            ]
            u = task._rand(len(ids))
            task.row[:] = torch.where(
                task.family == 0, pools[0][(u * len(pools[0])).long()], pools[1][(u * len(pools[1])).long()]
            )
            task.jit_pos.zero_()
            task.jit_vel.zero_()
        task.hold.fill_(0)
        initial = sim.state().clone()
        families = task.family.clone()
        for horizon in (0.80, 0.70, 0.62, 0.55, 0.45, 0.35, 0.25):
            sim.set_state(ids, initial)
            task.k.fill_(STRIKE_FRAME - 50)
            prev = torch.zeros_like(task.q0)
            qprev = task.q0.clone()
            history = None
            upright = torch.ones(len(ids), dtype=torch.bool, device=dev)
            for tick in range(50):
                task._tape = None
                tape = dict(task.tape())
                if 1 - tick * task.dt > horizon + 1e-6:
                    if args.cross_side:
                        early = tape["obs_tpos"].clone()
                        early[:, 1] = 2 * cfg.task.side_bounds[1] - early[:, 1]
                        tape["obs_tpos"] = early
                    else:
                        tape.update(
                            obs_tpos=task._idle_pos.expand(len(ids), 3),
                            obs_tvel=task._idle_vel.expand(len(ids), 3),
                            obs_tts=torch.full_like(tape["tts"], IDLE_TTS),
                        )
                frame = task.frame(sim.state(), prev, tape, noise=False)
                history = (
                    frame[:, None].repeat(1, cfg.frames, 1)
                    if history is None
                    else torch.cat((history[:, 1:], frame[:, None]), 1)
                )
                a = actor(history)
                cmd = task.qdes(a)
                sim.step(torch.where(task.delay[:, None], qprev, cmd))
                prev, qprev = a, cmd
                task.k += 1
                state = sim.state()
                upright &= state[:, 2] > 0.6
            task._tape = None
            tape = task.tape()
            pos, vel, normal = task.racket(task.kin(state), tape["sign"])
            pos_err = (pos - tape["tpos"]).norm(dim=-1)
            speed_err = (vel - tape["tvel"]).norm(dim=-1)
            face = (normal * torch.nn.functional.normalize(tape["tvel"], dim=-1)).sum(-1)
            for i in range(4):
                group = families == i
                near = (pos_err < 0.075) & upright & group
                composite = near & (speed_err < 0.5) & (face > 0.9659258)
                results.append([batch, horizon, i, int(group.sum()), int(near.sum()), int(composite.sum())])
    with args.out.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["batch", "notice_s", "family", "attempts", "within_75mm", "composite"])
        writer.writerows(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--boundary", action="store_true", help="standing rows within 8 cm of the hand split")
    p.add_argument(
        "--cross-side", action="store_true", help="show a mirrored provisional lateral target until reveal"
    )
    p.add_argument("--worlds", type=int, default=96)
    p.add_argument("--batches", type=int, default=4)
    p.add_argument("--seed", type=int, default=37)
    run(p.parse_args())
