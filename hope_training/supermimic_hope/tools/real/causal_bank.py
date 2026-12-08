"""Replay original four-stroke launches through the native packetizer, predictor and racket solve.

Run from anywhere with --binary pointing at the built commit_replay.cpp and --out DIR.
Times in the packet archive use the camera clock (launch = 0). Only XYZ exposures
are passed to the native process. Targets, side labels and intercept time are for scoring.
"""

import argparse
import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[4]
ASSETS = ROOT / "hope_training/whole_body_tracking/assets/wide_stroke_v26_urdf2_plane058_20261110"
CONFIG = ROOT / "hope_ws/src/hope_planner_cpp/config"
HORIZONS = (0.80, 0.70, 0.62, 0.55, 0.45, 0.35)
SPLIT = -0.275
# Original table-replay scene: HOME y=0, table centre y=-.34, near edge x=.58.
HOME_Y = -0.7625 + 0.34
EDGE = 0.58
TOP = 0.76


def launches(count, seed, split, boundary=False):
    with np.load(ASSETS / "physical_tuple_bank.npz") as b, np.load(ASSETS / "reference_adapter.npz") as a:
        f, pos, t = a["family"].astype(int), b["target_position_offset"], b["time_to_strike"]
        q = a["qualified"].astype(bool)
        lead = np.ceil(np.minimum(t, 1.2 - 1e-5) / 0.02) * 0.02
        q &= lead + 1e-6 >= np.take([0.50, 0.60, 0.58, 0.64], f)
        lo, hi = np.take([-0.58, SPLIT, -np.inf, 0.10], f), np.take([SPLIT, 0.10, -0.58, np.inf], f)
        q &= (pos[:, 1] >= lo) & (pos[:, 1] <= hi)
        p, v, w = (
            b[k] for k in ("physics_initial_position", "physics_initial_velocity", "physics_initial_spin")
        )
        valid = q & (b["physics_generated"] > 0) & np.isfinite(np.c_[p, v, w]).all(1) & (v[:, 0] < 0)
        total_candidates = int(valid.sum())
        parent = b["physics_parent_row"]
        holdout = (parent * 2654435761 % 4294967296) % 5 == 0
        valid &= holdout if split == "heldout" else ~holdout
        rng = np.random.default_rng(seed)
        if boundary:
            valid &= abs(pos[:, 1] - SPLIT) <= 0.08
        families = range(2) if boundary else range(4)
        rows = np.flatnonzero(valid) if count is None else np.concatenate(
            [rng.choice(np.flatnonzero(valid & (f == i)), count, replace=False) for i in families]
        )
        # Place the whole launch on the fixed deploy plane as in table_replay's scene transform.
        initial = p[rows].astype(float)
        initial[:, 0] -= pos[rows, 0]
        initial[:, 1] += HOME_Y
        initial[:, 2] -= TOP
        return (
            rows,
            f[rows],
            pos[rows],
            initial,
            v[rows].astype(float),
            w[rows].astype(float),
            int(q.sum()),
            total_candidates,
        )


def camera_tracks(p, v, spin, noise_mm, seed, audit_flight=False):
    """PPQ004 flight, single physical table with finite edges, RK4 substeps; 300 Hz camera."""
    p, v, spin = p.copy(), v.copy(), spin.copy()
    cfg = yaml.safe_load((ASSETS / "ball_physics.yaml").read_text())
    flight, table = cfg["flight"], cfg["contact"]["table"]
    radius = cfg["ball"]["radius"]
    dt = 1 / 900
    rng = np.random.default_rng(seed)
    samples = [p + rng.normal(0, noise_mm / 1000, p.shape)]
    truth = np.full((len(p), 4), np.nan)
    incoming = np.full((len(p), 6), np.nan)
    net_height = np.full(len(p), np.nan) if audit_flight else None
    home_bounces = np.zeros(len(p), np.int16) if audit_flight else None

    def accel(vv):
        return (
            -flight["k_d"] * np.linalg.norm(vv, axis=1)[:, None] * vv
            + flight["k_m"] * np.cross(spin, vv)
            - [0, 0, flight["g"]]
        )

    for i in range(1, 1351):
        prev, before_v = p.copy(), v.copy()
        a = accel(v)
        vb = v + a * dt / 2
        b = accel(vb)
        vc = v + b * dt / 2
        c = accel(vc)
        vd = v + c * dt
        p += (v + 2 * vb + 2 * vc + vd) * (dt / 6)
        v += (a + 2 * b + 2 * c + accel(vd)) * (dt / 6)
        hit = (
            (p[:, 2] <= radius)
            & (prev[:, 2] > radius)
            & (v[:, 2] < 0)
            & (p[:, 0] >= 0)
            & (p[:, 0] <= 2.74)
            & (p[:, 1] >= -1.525)
            & (p[:, 1] <= 0)
        )
        slip = v[hit, :2] + radius * np.stack((-spin[hit, 1], spin[hit, 0]), axis=1)
        size = np.linalg.norm(slip, axis=1)
        dv = (
            -np.minimum(table["a_t"] * size, table["mu_safety"] * (1 + table["e_eff"]) * abs(v[hit, 2]))[
                :, None
            ]
            * slip
            / np.maximum(size[:, None], 1e-12)
        )
        v[hit, :2] += dv
        v[hit, 2] *= -table["e_eff"]
        spin[hit, :2] += np.stack((dv[:, 1], -dv[:, 0]), axis=1) / (radius * cfg["ball"]["inertia_coeff"])
        p[hit, 2] = radius
        if audit_flight:
            net = (prev[:, 0] > 1.37) & (p[:, 0] <= 1.37)
            frac_net = (prev[net, 0] - 1.37) / (prev[net, 0] - p[net, 0])
            net_height[net] = prev[net, 2] + frac_net * (p[net, 2] - prev[net, 2])
            home_bounces += hit & (p[:, 0] < 1.37) & ~np.isfinite(truth[:, 0])
        crossed = (prev[:, 0] > 0) & (p[:, 0] <= 0) & ~np.isfinite(truth[:, 0])
        frac = prev[crossed, 0] / (prev[crossed, 0] - p[crossed, 0])
        truth[crossed, 0] = (i - 1 + frac) * dt
        truth[crossed, 1:] = prev[crossed] + frac[:, None] * (p[crossed] - prev[crossed])
        incoming[crossed, :3] = before_v[crossed] + frac[:, None] * (v[crossed] - before_v[crossed])
        incoming[crossed, 3:] = spin[crossed]
        if i % 3 == 0:
            samples.append(p + rng.normal(0, noise_mm / 1000, p.shape))
    result = np.stack(samples, axis=1), truth, incoming
    return (*result, net_height, home_bounces) if audit_flight else result


def replay_command(binary, mode):
    return [
        binary,
        CONFIG / "return_physics.yaml",
        CONFIG / "ball_physics_ppq004_20261020.yaml",
        CONFIG / "model21800_flight_packetizer.yaml",
        CONFIG / "model21800_hardware.yaml",
        "0.0",
        "2.2",
        "0.35",
        mode,
    ]


def native(binary, points, mode):
    data = np.column_stack((np.arange(len(points)) / 300, points)).astype(np.float64)
    result = subprocess.run(replay_command(binary, mode), input=data.tobytes(), stdout=subprocess.PIPE, check=True)
    return np.frombuffer(result.stdout, np.float64).reshape(-1, 17)


def score(packets, truth, receipt_delay, subset):
    result = []
    for horizon in HORIZONS:
        dy, fh_wrong, bh_wrong, fh, bh = [], 0, 0, 0, 0
        valid_fh = valid_bh = 0
        for events, end in zip(packets, truth):
            if not np.isfinite(end).all():
                continue
            y = end[2] - HOME_Y
            if subset == "boundary" and abs(y - SPLIT) > 0.05:
                continue
            fh += int(y <= SPLIT)
            bh += int(y > SPLIT)
            arrived = events[(events[:, 0] + receipt_delay <= end[0] - horizon) & (events[:, 13] == 1)]
            if len(arrived):
                valid_fh += int(y <= SPLIT)
                valid_bh += int(y > SPLIT)
                pred = arrived[-1, 6] - HOME_Y
                dy.append(abs(pred - y))
                fh_wrong += int(pred > SPLIT >= y)
                bh_wrong += int(pred <= SPLIT < y)
        result.append(
            dict(
                group=subset,
                lead_s=horizon,
                flights=fh + bh,
                valid=len(dy),
                fh=fh,
                valid_fh=valid_fh,
                fh_to_bh=fh_wrong,
                bh=bh,
                valid_bh=valid_bh,
                bh_to_fh=bh_wrong,
                median_abs_y_m=float(np.median(dy)) if dy else None,
                p90_abs_y_m=float(np.quantile(dy, 0.9)) if dy else None,
            )
        )
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--binary", type=Path, help="path to an existing native commit_replay binary")
    ap.add_argument("--per-family", type=int, default=32)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--noise-mm", type=float, default=1.0)
    ap.add_argument(
        "--boundary", action="store_true", help="sample standing targets within 8 cm for training enrichment"
    )
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--split", choices=["train", "heldout"], default="train")
    ap.add_argument("--mode", choices=["first-valid", "late-stream"], default="first-valid")
    args = ap.parse_args()
    if args.binary is None:
        from commit_replay import BINARY, build

        build()
        args.binary = BINARY
    rows, family, target, p, v, w, eligible, physical = launches(
        args.per_family, args.seed, args.split, args.boundary
    )
    points, truth, incoming = camera_tracks(p, v, w, args.noise_mm, args.seed + 1)
    # Offline scoring can read the clean crossing. Native input contains no terminal labels.
    with ThreadPoolExecutor(args.workers) as pool:
        packets = list(pool.map(lambda track: native(args.binary, track, args.mode), points))
    # Admissible reference: ball crosses above table and reconstructed y,z agree with
    # the saved bank strike within 3 cm. Retain the other rows in the audit archive.
    residual = np.linalg.norm(truth[:, 2:] - [HOME_Y, -TOP] - target[:, 1:], axis=1)
    match = np.isfinite(residual) & (truth[:, 3] >= 0.02) & (residual <= 0.03)
    kept = [x for x, good in zip(packets, match) if good]
    # 30 ms transport and 5 ms solve, followed by a 50 Hz policy tick.
    delays = 0.035
    delivered = []
    for events in kept:
        events = events.copy()
        events[:, 0] = np.ceil((events[:, 0] + delays) / 0.02 - 1e-9) * 0.02
        delivered.append(events)
    stats = sum((score(delivered, truth[match], 0.0, g) for g in ("all", "boundary")), [])
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out / "packets.npz",
        rows=rows,
        family=family,
        truth=truth,
        incoming=incoming,
        match=match,
        residual=residual,
        offsets=np.r_[0, np.cumsum([len(x) for x in packets])],
        packets=np.concatenate(packets),
        home_y=HOME_Y,
        edge=EDGE,
        top=TOP,
    )
    with (args.out / "lead.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=stats[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(stats)
    summary = dict(
        eligible=eligible,
        reconstructable_candidates=physical,
        sampled=len(rows),
        matched=int(match.sum()),
        unmatched=int((~match).sum()),
        seed=args.seed,
        noise_mm=args.noise_mm,
        mode=args.mode,
        split=args.split,
        boundary=args.boundary,
        candidates_per_family=args.per_family,
        matched_without_snapshot=sum(len(events) == 0 for events in kept),
        residual_median_m=float(np.nanmedian(residual)),
    )
    summary.update(
        bank_sha256=json.loads((ASSETS / "physical_tuple_bank.receipt.json").read_text())["bank_sha256"],
        camera_hz=300,
        physics_hz=900,
        policy_hz=50,
        residual_limit_m=0.03,
    )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
