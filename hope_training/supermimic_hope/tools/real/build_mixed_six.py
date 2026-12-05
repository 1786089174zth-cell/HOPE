"""Build sparse stroke teachers and audit the unmodified official FT48 bank.

Pass a checkout of nohope at e5e55fa. Its bounded IK solver checks contact on the
blade, clearance, net crossing and landing using MuJoCo. A failed fit never deletes a serve.
"""

import argparse
import importlib.util
import json
import multiprocessing
import sys
from pathlib import Path

import numpy as np

MODULE = Path(__file__).resolve().parents[2] / "supermimic_hope/core/mixed_six.py"
spec = importlib.util.spec_from_file_location("mixed_six", MODULE)
six = importlib.util.module_from_spec(spec)
spec.loader.exec_module(six)
COMMIT = "e5e55fae35caa6072d4d4b7a1842583bf8c08926"
FIELDS = ("delta_q", "delta_dq")
YE, ZE = np.linspace(-1, 0.7, 18), np.linspace(0.8, 1.6, 6)


def setup_solver(nohope):
    global fits
    sys.path.insert(0, str(nohope / "hope_training/supermimic_hope/tools"))
    import build_planner_six as b

    old = b.ASSETS
    b.NAMES = list(six.NAMES)
    with np.load(old / "physical_tuple_bank.npz") as bank, np.load(old / "reference_adapter.npz") as adapter:
        nom = {
            f: (
                bank["target_position_offset"][adapter["family"] == g],
                adapter["delta_q"][adapter["family"] == g],
            )
            for f, g in ((0, 0), (1, 1), (2, 2), (4, 3), (5, 4))
        }
    nom[3] = (np.zeros((1, 3)), np.zeros((1, 7)))
    fits = []
    simulation = None
    for i, name in enumerate(six.NAMES):
        b.ASSETS = six.BASE if i in (0, 1, 3) else six.ASSETS
        fit = b.Fit(i, *nom[i], simulation)
        simulation = fit.trace.model, fit.trace.data
        fits.append(fit)


def solve(job):
    row, f, p, cmd, vin, spin = job
    for offset, lift in ((0.0, 0.0), (0.04, 0.12)):
        res = fits[f].fit(
            p.astype(float), cmd.astype(float), vin.astype(float), spin.astype(float), offset, lift
        )
        if res is not None:
            return row, (f, res[1], res[2])
    return row, None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("nohope", type=Path)
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    source = args.nohope / "hope_training/whole_body_tracking/assets/stationary_shift_review_20261201"
    manifest = json.loads((source / "manifest.json").read_text())
    strokes = {s["name"]: s["sha256"] for s in manifest["stationary_strokes"]}
    hashes = {
        name: six.sha((six.BASE if i in (0, 1, 3) else six.ASSETS) / (name + ".npz"))
        for i, name in enumerate(six.NAMES)
    }
    if any(strokes.get(n, h) != h for n, h in hashes.items()) or six.sha(six.FT48) != six.FT48_SHA:
        raise ValueError("Wrong source motion set or professor bank")
    rng = np.random.default_rng(17)
    with np.load(six.FT48) as z:
        qualified = z["qualified"]
        allowed = qualified & z["source_legal"]
        points, cmd, inc, spin = (
            z[k] for k in ("target_position_offset", "target_velocity", "incoming_velocity", "incoming_spin")
        )
    size = len(allowed)
    families = six.styles(points[:, 1])
    pairs = {}
    with np.load(source / "planner_candidates.npz") as native:
        if str(native["source_sha"]) != six.FT48_SHA:
            raise ValueError("FT48 row mapping has the wrong parent")
        parents = native["source_row"]
        for file in ("planner_candidates", "compact_reference_additions", "compact_priority_pairs"):
            with np.load(source / (file + ".npz")) as z:
                ix = np.arange(len(parents)) if file == "planner_candidates" else z["parent"]
                raw = parents[ix]
                local = np.take([0, 1, 2, 4, 5, -1], z["family"])
                # The old return must have been checked at precisely this source command and contact point.
                good = (families[raw] == local) & allowed[raw] & (native["intercept_delay_s"][ix] == 0)
                good &= np.max(abs(points[raw] - native["ball_position_offset"][ix]), axis=1) < 1e-5
                for k in np.flatnonzero(good):
                    pairs.setdefault(int(raw[k]), (local[k], z["delta_q"][k], z["delta_dq"][k]))
    jobs = {}
    # Give underrepresented styles and the sparse corners the same chance of a paired example.
    for f in range(6):
        for iz in range(5):
            for iy in range(17):
                pool = np.flatnonzero(
                    allowed
                    & (families == f)
                    & (points[:, 1] >= YE[iy])
                    & (points[:, 1] < YE[iy + 1])
                    & (points[:, 2] >= ZE[iz])
                    & (points[:, 2] < ZE[iz + 1])
                )
                for i in rng.choice(pool, min(len(pool), 10), replace=False):
                    if i not in pairs:
                        jobs[i] = (i, f, points[i], cmd[i], inc[i], spin[i])
    with np.load(six.BASE / "physical_tuple_bank.npz") as z:
        vel = z["target_velocity"]
    for archive in ("train", "heldout", "train_boundary"):
        with np.load(six.ARCHIVES / archive / "packets.npz") as z:
            use = z["match"]
            rows, t, ball = z["rows"][use], z["truth"][use], z["incoming"][use]
            point = np.column_stack((np.full(len(t), 0.58), t[:, 2] + 0.4225, t[:, 3] + 0.76))
            fam = six.styles(point[:, 1])
            for f in range(6):
                pool = np.flatnonzero(fam == f)
                for k in rng.choice(pool, min(len(pool), 150 if archive == "train" else 45), replace=False):
                    key = size + int(rows[k])
                    jobs[key] = (key, f, point[k], vel[rows[k]], ball[k, :3], ball[k, 3:])
    with multiprocessing.Pool(args.workers, initializer=setup_solver, initargs=(args.nohope,)) as pool:
        for j, (row, result) in enumerate(pool.imap_unordered(solve, jobs.values(), chunksize=4)):
            if result is not None:
                pairs[row] = result
            if j % 300 == 0:
                print("fit", j, "/", len(jobs), "teachers", len(pairs), flush=True)
    raw = np.array(sorted(pairs))
    f, dq, dv = zip(*(pairs[k] for k in raw))
    teacher = six.ASSETS / "teachers.npz"
    np.savez_compressed(
        teacher, raw=raw, family=np.asarray(f), delta_q=np.asarray(dq, "f4"), delta_dq=np.asarray(dv, "f4")
    )
    base = json.loads((six.BASE / "manifest.json").read_text())
    out = {k: base[k] for k in ("joint_order", "strike_frame")}
    out.update(
        strokes=hashes,
        reference_manifest_sha256=six.sha(six.BASE / "manifest.json"),
        nohope_commit=COMMIT,
        ft48_sha256=six.FT48_SHA,
        teachers_sha256=six.sha(teacher),
    )
    (six.ASSETS / "manifest.json").write_text(json.dumps(out, indent=2) + "\n")
    sel = allowed & (abs(points[:, 0] - 0.58) < 1e-4)
    count = np.histogram2d(points[sel, 1], points[sel, 2], bins=(YE, ZE))[0].astype(int)
    cfg = json.loads((six.ARCHIVES / "contract.json").read_text())
    cfg.update(style_cuts=six.CUTS, style_lanes=six.LANES, style_names=six.NAMES)
    # Six bounded public action codes; lock thresholds for new motions initially use their reference preparation.
    cfg["style_lock_lead_s"] = [0.70, 0.55, 0.86, 0.62, 0.86, 0.74]
    for side in (0, 1):
        m = qualified & (families % 2 == side)
        for key, v in (("position_support", points), ("velocity_support", cmd)):
            legacy = np.array(cfg[key][side]).reshape(3, 2)
            bounds = np.column_stack(
                (np.minimum(legacy[:, 0], v[m].min(0)), np.maximum(legacy[:, 1], v[m].max(0)))
            )
            bounds = np.column_stack((np.floor(bounds[:, 0] * 1000), np.ceil(bounds[:, 1] * 1000))) / 1000
            cfg[key][side] = bounds.ravel().tolist()
        cfg["position_support"][side][3 if side == 0 else 2] = cfg["split_y"]
    (six.ASSETS / "contract.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(
        "qualified legal",
        allowed.sum(),
        "exact plane",
        sel.sum(),
        "coverage",
        np.sum(count > 0),
        "teacher counts",
        np.bincount(f, minlength=6).tolist(),
        flush=True,
    )


if __name__ == "__main__":
    main()
