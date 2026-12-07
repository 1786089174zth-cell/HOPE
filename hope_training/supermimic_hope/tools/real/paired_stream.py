"""Paired held-out rolls from identical standing states, scored against the MuJoCo blade mesh."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import train  # noqa: F401  (register the training runtime before evaluate imports it)

sys.path.insert(0, str(ROOT / "tools/supergate"))
from check_window_landing import score
from evaluate import from_dict
from supermimic_hope.core.causal_stream import CausalBank, LOCK_SLOT, RADIUS_SLOT
from supermimic_hope.core.mixed_six import legal_return_summary
from supermimic_hope.core.nets import Actor, CAUSAL_ARCH
from supermimic_hope.core.trainer import FourStrokeTask, TrainCfg, WarpSim
from supermimic_hope.core.task import STRIKE_FRAME


@torch.no_grad()
def run(args):
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = from_dict(TrainCfg, payload["config"])
    reference = args.reference_actor and cfg.actor_architecture == "dual_body_mlp_v1"
    if not reference and cfg.actor_architecture != CAUSAL_ARCH:
        raise ValueError("Expected a checkpoint trained with causal four-stroke observations")
    cfg.task.planner_replay_split, cfg.task.causal_stream_probability = "heldout", 1.0
    cfg.task.stand_probability = 1.0
    sim = WarpSim(args.worlds, cfg.device, cfg.sim, seed=args.seed)
    task = FourStrokeTask(sim, cfg.task, seed=args.seed)
    actor = Actor(cfg.frames, cfg.actor_hidden, task.active, architecture=cfg.actor_architecture).to(cfg.device)
    actor.load_state_dict(payload["actor_ema"])
    del payload
    # Retain the actual bank-row order across modes, including flights without any forecast.
    base = task.causal
    verified = task.heldout_ik_verified[base.rows].cpu().numpy() if task.mixed_six else None
    modes = {"delayed": base}
    for mode, variant, first in (
        ("late", "late", False),
        ("immediate", "immediate", False),
        ("first_only", "delayed", True),
    ):
        modes[mode] = CausalBank(
            "heldout", variant, first, task.raw_bank_rows, cfg.device, task.dt, STRIKE_FRAME,
            mixed_offset=task.mixed_offset, revised=cfg.task.mixed_six_revised,
            early_prepare=cfg.task.mixed_six_early_prepare, selector=task.selector,
            row_families=task.q_family.cpu().numpy() if task.selector is not None else None,
        )
        np.testing.assert_array_equal(base.raw_rows, modes[mode].raw_rows)
    rng = np.random.default_rng(args.seed)
    selection = rng.permutation(len(base.raw_rows))[: args.limit]
    ids = torch.arange(args.worlds, device=cfg.device)
    out = []
    for start in range(0, len(selection), args.worlds):
        group = selection[start : start + args.worlds]
        idx = torch.tensor(np.resize(group, args.worlds), device=cfg.device)
        task.reset(ids)
        initial = sim.state().clone()
        task.hold.zero_()
        task.row[:] = base.rows[idx]
        task.family[:] = task.q_family[task.row]
        task.causal_id[:] = idx
        task.causal_active.fill_(True)
        task.jit_pos[:] = base.intercept[idx] - task.q_pos[task.row]
        task.jit_vel.zero_()
        for mode, bank in modes.items():
            task.causal = bank
            task.causal_pose.fill_(-1)
            sim.set_state(ids, initial)
            history = None
            prev = torch.zeros_like(task.q0)
            previous_command = task.q0.clone()
            states, racket_positions = [], []
            for tick in range(STRIKE_FRAME + 6):
                task.k.fill_(tick)
                task._tape = None
                state = sim.state()
                if tick >= STRIKE_FRAME - 5:
                    states.append(state.cpu().numpy())
                    racket_positions.append(
                        task.racket(task.kin(state), torch.ones_like(task.notice))[0].cpu().numpy()
                    )
                obs = task.frame(state, prev, task.tape(), noise=False)
                if reference:
                    # The archived actor has no uncertainty or lock inputs. Restore its passive action channels.
                    obs[:, [RADIUS_SLOT, LOCK_SLOT]] = 0
                history = (
                    obs[:, None].repeat(1, cfg.frames, 1)
                    if history is None
                    else torch.cat((history[:, 1:], obs[:, None]), 1)
                )
                prev = actor(history)
                cmd = task.qdes(prev)
                sim.step(torch.where(task.delay[:, None], previous_command, cmd))
                previous_command = cmd
            n = len(group)
            truth = bank.intercept[idx][:n].cpu().numpy()
            signs = np.where(truth[:, 1] <= -0.275, 1, -1)
            family = task._reference_family()[:n].cpu().numpy()
            if task.selector is not None:
                nominal = task.q_family[task.row[:n]].cpu().numpy()
                signs = np.where(nominal % 2 == 0, 1, -1)
                pairs = task.teacher_pairs[task.row[:n]].cpu().numpy() != 0
            incoming = bank.incoming[idx][:n].cpu().numpy()
            mesh = dict(touch=np.zeros((n, 1), bool), touch_time=np.full((n, 1), np.nan))
            score(
                np.arange(-5, 6) * task.dt,
                np.stack(states, axis=1)[:n],
                family,
                truth,
                incoming[:, :3],
                incoming[:, 3:],
                np.array([0.0]),
                0.58 + 1.37,
                mesh_result=mesh,
                arrival_offset=bank.contact_offset[idx][:n].cpu().numpy(),
                table_y=-0.34,
            )
            dist = np.linalg.norm(np.stack(racket_positions, axis=1)[:n] - truth[:, None], axis=-1)
            closest_tick = np.argmin(dist, axis=1)
            physical_time = bank.contact_offset[idx][:n].cpu().numpy()
            closest_delay = (closest_tick - 5) * task.dt - physical_time
            tables = (bank.pose_tables[task.causal_pose.clamp_min(0), idx] if bank.pose_tables is not None else bank.tables[idx])
            packets = tables[:n].cpu().numpy()
            first_sides = bank.first_side[idx][:n].cpu().numpy()
            for j, row in enumerate(group):
                locks = np.flatnonzero(packets[j, :, 8])
                style_locks = np.flatnonzero(packets[j, :, 10]) if task.mixed_six else []
                first = np.flatnonzero(packets[j, :, 9])
                lock = int(packets[j, 0, 8])
                out.append(
                    dict(
                        row=int(bank.raw_rows[row]),
                        mode=mode,
                        family=int(family[j]),
                        **(dict(has_verified_ik=int(verified[row])) if verified is not None else {}),
                        initial_side=int(first_sides[j]),
                        **(dict(preferred_side=int(signs[j]), nominal_family=int(nominal[j]),
                                locked_stroke_verified=int(packets[j, 0, 10] > 0 and pairs[j, family[j]]))
                           if task.selector is not None else dict(true_side=int(signs[j]))),
                        locked_side=lock,
                        **(dict(locked_stroke=int(packets[j, 0, 10]),
                                style_lock_lead_s=max(style_locks) * task.dt if len(style_locks) else None)
                           if task.mixed_six else {}),
                        **(dict(first_stroke=int(packets[j, max(first), 11]) if len(first) else 0)
                           if task.early_prepare else {}),
                        first_lead_s=max(first) * task.dt if len(first) else None,
                        lock_lead_s=max(locks) * task.dt if len(locks) else None,
                        late_swing_proxy=int(
                            (lock != 0 and pairs[j, int(lock < 0)::2].any() if task.selector is not None else lock == signs[j])
                            and not mesh["touch"][j, 0]
                            and dist[j, closest_tick[j]] < 0.085
                            and closest_delay[j] > 0.02
                        ),
                        mesh_contact=int(mesh["touch"][j, 0]),
                        legal_return=int(mesh["legal"][j, 0]),
                    )
                )
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)
    for mode in modes:
        rows = [r for r in out if r["mode"] == mode]
        seen = [r for r in rows if r["first_lead_s"] is not None]
        print(f"{mode}: legal {sum(r['legal_return'] for r in rows)}/{len(rows)} overall, "
              f"{sum(r['legal_return'] for r in seen)}/{len(seen)} with a public target, "
              f"{len(rows) - len(seen)} without a packet")
        if verified is not None:
            subset = [r for r in rows if r["has_verified_ik"]]
            for label, group in (("all", rows), ("with_verified_ik", subset)):
                summary = legal_return_summary(len(group), sum(r["legal_return"] for r in group))
                rate = summary["legal_return_rate"]
                print(f"  {label}: {summary['legal_returns']}/{summary['attempts']} "
                      f"({format(rate, '.2%') if rate is not None else 'n/a'})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--reference-actor",
        action="store_true",
        help="evaluate the frozen legacy four-stroke EMA as a diagnostic",
    )
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--worlds", type=int, default=48)
    ap.add_argument("--seed", type=int, default=37)
    run(ap.parse_args())
