"""Fit only the publicly selected strokes. Keep failed attempts in the audit."""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import verify_six_bank as audit
from scipy.spatial import cKDTree
from supermimic_hope.core import mixed_six as six


def fit(clock, seeds, data):
    codes = data["codes"]
    xyz, cmd = data["pos"], data["cmd"]
    qs = np.column_stack((xyz, data["incoming"], data["contact_offset"]))
    features = audit.features(xyz, cmd)
    stage = np.zeros((len(codes), 6), np.int8)
    parameters = np.full((len(codes), 6, 17), np.nan, "f4")
    for f, (pool, tree) in enumerate(seeds):
        ids = np.flatnonzero((codes == f).any(1))
        if not len(ids):
            continue
        base = clock.base[f, audit.STRIKE_FRAME]
        lo = np.maximum(-audit.CAP, np.asarray(audit.a3.QDES_LO)[audit.ADAPTED] - base[13 + audit.ADAPTED])
        hi = np.minimum(audit.CAP, np.asarray(audit.a3.QDES_HI)[audit.ADAPTED] - base[13 + audit.ADAPTED])
        sign = 1 if f % 2 == 0 else -1
        for patch, lift in ((0.0, 0.0), (-0.038 * sign, 0.036)):
            if not len(ids):
                break
            near = tree.query(features[ids])[1]
            result = clock.native.fit(
                base, xyz[ids], cmd[ids], pool[near, :10], np.stack([lo, hi]), sign, patch, lift
            )
            pose = (result[:, 17] <= 0.040) & (result[:, 18] >= 0.985)
            vel = result[:, 19] <= 0.32
            prm = result[:, :17].astype("f4")
            grade, _ = clock.grade(f, prm, qs[ids], cmd[ids], data["notice"][ids], pose, vel)
            stage[ids, f] = np.maximum(stage[ids, f], grade)
            ok = grade == audit.PASS
            parameters[ids[ok], f] = prm[ok]
            ids = ids[~ok]
    return stage, parameters


def run(out, count, native, threads):
    os.environ.update(HOPE_EXPERIMENT_TWO_PACKET="1", HOPE_COHERENT_TWO_PACKET="1")
    clock = audit.Clocks(audit.PKG / "configs/ft48_v11_fresh_s17.json", native, threads)
    task = clock.task
    params = task.teacher_params.cpu().numpy()
    pairs = task.teacher_pairs.cpu().numpy()
    src = task.q_pos.cpu().numpy()
    targets = task.q_vel.cpu().numpy()
    features = audit.features(src, targets)
    seeds = []
    for f in range(6):
        ok = pairs[:, f] > 0
        seeds.append((params[pairs[ok, f]], cKDTree(features[ok])))
    model = audit.mujoco.MjModel.from_xml_path(str(audit.a3.GATE3_XML))
    polygon, mid = audit.blade_outline(model)
    engines = {
        -0.34: clock.native,
        0.0: native.Batch(
            str(audit.a3.GATE3_XML), list(audit.a3.JOINTS), list(audit.ADAPTED), polygon, mid, threads, 0.0
        ),
    }
    # V11's fixed repairs kept an older teacher. Fit against the new command.
    with np.load(six.ASSETS / "v11_targets.npz") as z:
        ix = np.searchsorted(task.raw_bank_rows, z["raw"])
        fixed = {
            "codes": z["family"][:, None],
            "pos": src[ix],
            "cmd": targets[ix],
            "incoming": np.column_stack((task.q_vin.cpu().numpy()[ix], task.q_spin.cpu().numpy()[ix])),
            "notice": task.q_lead.cpu().numpy()[ix],
            "contact_offset": np.zeros(len(ix)),
        }
        stage, prm = fit(clock, seeds, fixed)
        ok = (stage == audit.PASS).any(1) & ~z["skip"]
        np.savez_compressed(
            out / "fixed.npz",
            raw=z["raw"],
            family=z["family"],
            ok=ok,
            params=prm[np.arange(len(ix)), z["family"]],
            stage=stage,
        )
        print("fixed", len(ix), int(ok.sum()), flush=True)
    for j in range(count):
        dest = out / f"ik-{j:03d}.npz"
        if dest.exists():
            continue
        path = out / f"poses-{j:03d}.npz"
        for _ in range(600):
            if path.exists():
                break
            time.sleep(1)
        t = time.time()
        with np.load(path) as z:
            data = {k: z[k] for k in z.files if k != "tables"}
        clock.table_y = round(float(data["center"][0]), 2)
        clock.native = engines[clock.table_y]
        stage, prm = fit(clock, seeds, data)
        ok = np.take_along_axis(stage, data["codes"].astype(int), axis=1).min(1) == audit.PASS
        np.savez(dest, stage=stage, params=prm, ok=ok, row=data["row"])
        print(
            j,
            len(ok),
            int(ok.sum()),
            np.bincount(stage[stage > 0], minlength=13),
            round(time.time() - t, 2),
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--shards", type=int, default=50)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    run(args.out, args.shards, audit.compile_native(args.out), args.threads)
