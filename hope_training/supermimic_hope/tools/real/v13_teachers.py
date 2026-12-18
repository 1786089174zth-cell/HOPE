"""Generate separate six-action candidate tables. No training and no SuperGate rows."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

import verify_six_bank as v
from v12_ik import fit


def constrained_rates(result, clock, f):
    """Bound each arm rate using the complete sampled position AND velocity curves.

    Clamp one active component at a time, then re-solve the remaining damped
    least squares problem. The unmodified full motion and contact tests decide
    acceptance, even if an interval is empty or a coefficient is numerically zero.
    """
    delta = result[:, 3:10]
    lo, hi = np.full_like(delta, -10.), np.full_like(delta, 10.)
    for p, lower, upper in [(clock.gate_pos[f].numpy(), clock.lo.numpy()[3:], clock.hi.numpy()[3:]),
                            (clock.gate_vel[f].numpy(), -16., 16.)]:
        p = p[np.abs(p[:, 11]) > 1e-7]
        offset = p[None, :, 3:10] + delta[:, None] * p[None, :, 10, None]
        slope = p[None, :, 11, None]
        a, b = (lower - offset) / slope, (upper - offset) / slope
        lo = np.maximum(lo, np.minimum(a, b).max(1))
        hi = np.minimum(hi, np.maximum(a, b).min(1))
    jac = result[:, 20:41].reshape(-1, 3, 7)
    target, rate = result[:, 41:44], result[:, 10:17].copy()
    frozen = np.zeros_like(rate, dtype=bool)
    for _ in range(7):
        excess = np.maximum(rate - hi, lo - rate)
        ids = np.flatnonzero((excess.max(1) > 1e-7) & (lo <= hi).all(axis=1))
        if not len(ids):
            break
        frozen[ids, excess[ids].argmax(1)] = True
        fixed = np.where(frozen[ids], np.clip(rate[ids], lo[ids], hi[ids]), 0.)
        m = jac[ids] * (~frozen[ids])[:, None, :]
        mt = m.transpose(0, 2, 1)
        rhs = target[ids] - (jac[ids] @ fixed[:, :, None])[:, :, 0]
        solution = np.linalg.solve(m @ mt + np.eye(3) * .035**2, rhs[:, :, None])
        rate[ids] = fixed + (mt @ solution)[:, :, 0]
    result[:, 10:17] = rate
    result[:, 19] = np.linalg.norm((jac @ rate[:, :, None])[:, :, 0] - target, axis=1)


def repair(clock, seeds, d, stages, params):
    xyz, cmd = d["pos"], d["cmd"]
    inputs = np.column_stack((xyz, d["incoming"], d["contact_offset"]))
    features = v.features(xyz, cmd)
    for f, (pool, tree) in enumerate(seeds):
        ids = np.flatnonzero(stages[:, f] == v.STAGES.index("clip_joint_limit"))
        if not len(ids):
            continue
        base = clock.base[f, v.STRIKE_FRAME]
        low = np.maximum(-v.CAP, np.asarray(v.a3.QDES_LO)[v.ADAPTED] - base[13+v.ADAPTED])
        high = np.minimum(v.CAP, np.asarray(v.a3.QDES_HI)[v.ADAPTED] - base[13+v.ADAPTED])
        # Same shoulder-roll pose bound used in the independent diagnostic.
        j = list(v.ADAPTED).index(18)
        p = clock.gate_pos[f].numpy()
        p = p[p[:, 10] > .001]
        low[j] = max(low[j], ((clock.lo.numpy()[j] - p[:, j])/p[:, 10]).max())
        high[j] = min(high[j], ((clock.hi.numpy()[j] - p[:, j])/p[:, 10]).min())
        if np.any(low > high):
            continue
        sign = 1 if f % 2 == 0 else -1
        for patch, lift in ((0., 0.), (-.038 * sign, .036)):
            if not len(ids):
                break
            seed = pool[tree.query(features[ids])[1], :10]
            result = clock.native.fit_with_jacobian(base, xyz[ids], cmd[ids], seed,
                                                    np.stack([low, high]), sign, patch, lift)
            constrained_rates(result, clock, f)
            prm = result[:, :17].astype("f4")
            pose = (result[:, 17] <= .04) & (result[:, 18] >= .985)
            grade, _ = clock.grade(f, prm, inputs[ids], cmd[ids], d["notice"][ids], pose, result[:, 19] <= .32)
            stages[ids, f] = np.maximum(stages[ids, f], grade)
            ok = grade == v.PASS
            params[ids[ok], f] = prm[ok]
            ids = ids[~ok]


def engines(out, threads):
    torch.manual_seed(17)
    np.random.seed(17)
    native = v.compile_native(out.resolve())
    # Match the V12 build recipe. Only training-split seed poses are used.
    clock = v.Clocks(v.PKG/"configs/ft48_v11_fresh_s17.json", native, threads, cpu=True)
    task = clock.task
    pairs = task.teacher_pairs.cpu().numpy()
    params = task.teacher_params.cpu().numpy()
    x = v.features(task.q_pos.cpu().numpy(), task.q_vel.cpu().numpy())
    seeds = []
    for f in range(6):
        active = pairs[:, f] > 0
        seeds.append((params[pairs[active, f]], cKDTree(x[active])))
    model = v.mujoco.MjModel.from_xml_path(str(v.a3.GATE3_XML))
    hull, mid = v.blade_outline(model)
    by_home = {-.34: clock.native, 0.: native.Batch(str(v.a3.GATE3_XML), list(v.a3.JOINTS),
                                                  list(v.ADAPTED), hull, mid, threads, 0.)}
    return clock, seeds, by_home


def build(out, threads, start, step, batch):
    out.mkdir(exist_ok=True, parents=True)
    source = v.six.ASSETS / "v12_bank.json"
    manifest = json.loads(source.read_text())
    expected = json.loads((v.PKG/"configs/ft48_v12_fresh_s17.json").read_text())["task"]
    if v.digest(source) not in expected.values():
        raise ValueError("V12 input manifest hash mismatch")
    clock, seeds, by_home = engines(out, threads)
    for name, sha in list(manifest["files"].items())[start::step]:
        path = source.parent/name
        if v.digest(path) != sha:
            raise ValueError(name)
        dest = out / ("candidates_" + name)
        if dest.exists():
            raise FileExistsError(dest)
        with np.load(path) as archive:
            raw = {k: archive[k] for k in ("row","parent","pos","cmd","incoming","contact_offset","notice","center","codes","available","params")}
        n = len(raw["row"])
        if not np.array_equal(raw["row"],raw["parent"]) or not np.isin(raw["center"], np.array([0.,-.34],"f4")).all():
            raise ValueError("unexpected HOME or identity")
        before = np.zeros((n, 6), "i1")
        after = before.copy()
        fitted = np.full((n, 6, 17), np.nan, "f4")
        tick = time.monotonic()
        for center, engine in by_home.items():
            clock.table_y, clock.native = center, engine
            selection = np.flatnonzero(raw["center"] == np.float32(center))
            for i in range(0, len(selection), batch):
                ids = selection[i:i+batch]
                d = {k: raw[k][ids] for k in ("pos","cmd","incoming","contact_offset","notice")}
                d["codes"] = np.broadcast_to(np.arange(6), (len(ids), 6))
                grades, params = fit(clock, seeds, d)
                before[ids] = grades
                repair(clock, seeds, d, grades, params)
                after[ids], fitted[ids] = grades, params
                if i % (4*batch) == 0:
                    print(name, center, i+len(ids), len(selection), round(time.monotonic()-tick,1), flush=True)
        verified = after == v.PASS
        if not np.array_equal(verified, np.isfinite(fitted).all(2)):
            raise ValueError("IK result mismatch")
        # Preserve the exact original certified solutions as a separate fallback.
        available = verified | raw["available"]
        fitted[raw["available"]] = raw["params"]
        if not np.isfinite(fitted[available]).all() or not np.take_along_axis(available, raw["codes"], axis=1).all():
            raise ValueError("Invalid fallback teacher")
        v.atomic_npz(dest, row=raw["row"], available=available, params=fitted[available],
                     before=before, after=after, source_sha256=sha)
        print("saved", name, n, int(available.sum()), "original recheck failures",
              int((raw["available"] & ~verified).sum()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--batch", type=int, default=512)
    args = parser.parse_args()
    if min(args.batch,args.step,args.threads) < 1 or args.start < 0:
        parser.error("Invalid sharding or batch")
    os.environ.update(HOPE_EXPERIMENT_TWO_PACKET="1", HOPE_COHERENT_TWO_PACKET="1")
    build(args.output, args.threads, args.start, args.step, args.batch)
