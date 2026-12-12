"""Refine TRAIN teachers with native IK and paired MuJoCo PD rollouts. No policy or holdout."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import verify_six_bank as audit
from mujoco import rollout

K = audit.STRIKE_FRAME
J = audit.ADAPTED


def metrics(c, f, state, pos, vel):
    flat = state.reshape(-1, 75)
    face = torch.full((len(flat),), 1. if f % 2 == 0 else -1.)
    p, v, n = (a.view(len(pos), -1, 3) for a in c.task.racket(c.task.kin(flat), face))
    goal = c.tensor(vel)
    target = torch.nn.functional.normalize(goal, dim=1)
    dot = (n*target[:, None]).sum(-1)
    angle = torch.rad2deg(dot.clamp(-1, 1).acos())
    dist = (c.tensor(pos)-p[:, -1]-n[:, -1]*(.0204 if f % 2 == 0 else .0336)).norm(dim=1)
    dv = (v[:, -1]-goal).norm(dim=1)
    return np.stack((dist.numpy()*100, angle[:, -1].numpy(), dv.numpy(), angle.mean(1).numpy()), 1)


def track(c, f, states, pos, vel):
    """Position, face, velocity, mean face over the last three ticks, acceleration, torque, height."""
    t = c.task
    sim = t.sim
    m, ix = sim.model, sim.ix
    n, ticks = states.shape[:2]
    initial = np.zeros((n, 1 + m.nq + m.nv))
    initial[:, 1:8] = t.hold_ref[:7]
    initial[:, 1+ix["qpos"]] = t.hold_ref[13:44]
    cmd = (states[:, :, 13:44] + c.tensor(sim.kd/sim.kp)*states[:, :, 44:]).clamp(t.soft_lo, t.soft_hi)
    weight = (torch.arange(1, ticks+1)/4).clamp_max(1)[None, :, None]
    cmd = torch.lerp(t.hold_ref[13:44], cmd, weight)
    ctrl = np.repeat(cmd.numpy().astype(float), sim.substeps, axis=1)
    data, _ = rollout.rollout(m, sim.data, initial, ctrl)
    if not np.isfinite(data).all() or not (np.diff(data[:, :, 0], axis=1) > 0).all():
        raise ValueError("PD diverged")
    st = c.tensor(np.concatenate((initial[:, None], data[:, sim.substeps-1::sim.substeps]), 1))
    s = torch.cat((st[:, :, 1:8], st[:, :, 1+m.nq:7+m.nq], st[:, :, 1+ix["qpos"]],
                   st[:, :, 1+m.nq+ix["dof"]]), 2)
    motor = t.torque_demand(s[:, :-1].reshape(-1, 75), cmd.reshape(-1, 31)).reshape(n, ticks, 31)
    acc = torch.diff(s[:, :, 44+J], dim=1)/c.dt
    return np.c_[metrics(c, f, s[:, -3:], pos, vel), acc.square().mean((1, 2)).sqrt().numpy(),
                 motor[:, :, J].amax((1, 2)).numpy(), st[:, :, 3].amin(1).numpy()]


def reference(c, f, params, pos, vel):
    s = c.adapted(f, params, np.arange(K-2, K+1))
    return metrics(c, f, s, pos, vel)


@torch.inference_mode()
def check(recipe, native, out, threads):
    torch.manual_seed(17)
    c = audit.Clocks(recipe, native, threads, cpu=True)
    t = c.task
    if t.cfg.refined_ik_sha256 or not t.cfg.reachable or t.cfg.planner_replay_split != "train":
        raise ValueError("Use the unrefined v8 TRAIN recipe")
    rng = np.random.default_rng(17)
    records, audits = [], []
    for f in range(6):
        pool = t.teacher_pools[f].numpy()
        if f == 1:
            y, z = t.q_pos[pool, 1:].numpy().T
            waist = pool[(abs(y) <= .15) & (z >= .90) & (z < 1.15)]
            pool = np.r_[rng.permutation(waist)[:256], rng.permutation(np.setdiff1d(pool, waist))]
        else:
            pool = rng.permutation(pool)
        # Spend the rollout budget on the highest public face/velocity residuals.
        candidates = pool[:16384]
        seed = t.teacher_params[t.teacher_pairs[candidates, f].long()].numpy()
        residual = reference(c, f, seed, t.q_pos[candidates].numpy(), t.q_vel[candidates].numpy())
        worst = np.argsort(-(residual[:, 1] + 6*residual[:, 2] + .25*residual[:, 3]))
        ids = np.unique(np.r_[pool[:512], candidates[worst[:2048]]])
        base = c.base[f, K]
        joints = base[13+J]
        bounds = np.stack((np.maximum(-audit.CAP, np.asarray(audit.a3.QDES_LO)[J]-joints),
                           np.minimum(audit.CAP, np.asarray(audit.a3.QDES_HI)[J]-joints)))
        old = t.teacher_params[t.teacher_pairs[ids, f].long()].numpy()
        pos, vel = t.q_pos[ids].numpy(), t.q_vel[ids].numpy()
        q = np.c_[pos, t.q_vin[ids].numpy(), t.q_spin[ids].numpy(), np.zeros(len(ids))]
        notice = t.q_lead[ids].numpy()
        before = reference(c, f, old, pos, vel)
        best, trial = before.copy(), old.copy()
        weights = np.array([.35, 1., 6., .4])
        for patch, lift in [(0., 0.), (0., .02), (.015, 0.), (-.015, 0.), (.005, .005), (-.005, .005)]:
            x = c.native.fit(base, pos, vel, old[:, :10].copy(), bounds, 1 if f%2 == 0 else -1, patch, lift)
            candidate = x[:, :17].astype("f4")
            candidate[~np.isfinite(candidate).all(1)] = old[~np.isfinite(candidate).all(1)]
            pose, speed = c.exact_pose(f, candidate, q, vel)
            score = reference(c, f, candidate, pos, vel)
            better = (pose & speed & (score @ weights < best @ weights - .01)
                      & (score[:, 1] <= before[:, 1]+.02) & (score[:, 2] <= before[:, 2]+.01))
            i = np.flatnonzero(better)
            if not len(i):
                continue
            stage, _ = c.grade(f, candidate[i], q[i], vel[i], notice[i], pose[i], speed[i])
            chosen = i[stage == audit.PASS]
            best[chosen], trial[chosen] = score[chosen], candidate[chosen]
        shortlist = np.flatnonzero(np.any(trial != old, axis=1))
        count = 0
        for start in range(0, len(shortlist), 64):
            i = shortlist[start:start+64]
            def replay(params):
                return track(c, f, c.adapted(f, params[i], np.arange(K-22, K+1)), pos[i], vel[i])
            a, b = replay(old), replay(trial)
            keep = ((b[:, :4] @ weights < a[:, :4] @ weights) & (b[:, 1] <= a[:, 1])
                    & (b[:, 0] <= a[:, 0]+.2) & (b[:, 2] <= a[:, 2]+.02)
                    & (b[:, 4] <= a[:, 4]*1.02) & (b[:, 5] <= a[:, 5]*1.02)
                    & (b[:, 6] >= a[:, 6]-.005))
            for k, j in enumerate(i):
                raw = t.raw_bank_rows[ids[j]]
                audits.append([raw, f, keep[k], *before[j], *best[j], *a[k], *b[k]])
                if keep[k]:
                    records.append((raw, f, trial[j]))
            count += keep.sum()
        print(f+1, "sample, mesh pass, PD retained", len(ids), len(shortlist), count, flush=True)
    if len({r[1] for r in records}) != 6:
        raise ValueError("Incomplete six-stroke refit")
    raw, family, params = map(np.asarray, zip(*records))
    audit.atomic_npz(out/"reachable_ik.npz", selector=np.array(t.cfg.verified_selector_sha256),
                     raw=raw, family=family, params=params)
    np.save(out/"paired.npy", np.array(audits))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build = args.out.resolve()/"build"
    build.mkdir(parents=True, exist_ok=True)
    check(args.recipe, audit.compile_native(build), args.out, 6)
