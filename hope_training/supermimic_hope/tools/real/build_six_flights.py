"""Generate six-stroke field-spin replays and physically simulated left-edge incoming flights."""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from supermimic_hope.core import mixed_six as six
from causal_bank import HOME_Y, camera_tracks, launches, native, replay_command


def edge_launches(count, seed):
    """Sample opponent launches, then stratify legal tracks by their resulting impact Y."""
    rng = np.random.default_rng(seed)
    buckets = [[] for _ in range(8)]
    while min(map(len, buckets)) < count // len(buckets):
        n = 1024
        p = rng.uniform([1.7, -0.95, 0.25], [2.7, -0.30, 0.70], (n, 3))
        v = rng.uniform([-4.2, 0.85, 0.75], [-2.5, 2.0, 2.7], (n, 3))
        w = rng.uniform(-50, 50, (n, 3))
        clean, t, _ = camera_tracks(p, v, w, 0.0, seed)
        x, _, z = clean.transpose(2, 0, 1)
        net_idx = np.argmax(x <= 1.37, axis=1)
        clear = z[np.arange(n), net_idx] > 0.1525 + 0.02
        dz = np.diff(z, axis=1)
        bounce = (dz[:, :-1] < 0) & (dz[:, 1:] > 0) & (z[:, 1:-1] < 0.03)
        home_bounce = (bounce & (x[:, 1:-1] > 0) & (x[:, 1:-1] < 1.37)).sum(1) == 1
        y, height = t[:, 2] - HOME_Y, t[:, 3] + 0.76
        valid = (
            clear
            & home_bounce
            & (y >= 0.50)
            & (y <= 0.660)
            & (height >= 0.80)
            & (height <= 1.47)
            & (t[:, 0] <= 1.18)
        )
        for i in np.flatnonzero(valid):
            bucket = buckets[min(7, int((y[i] - 0.50) / 0.02))]
            if len(bucket) < count // len(buckets):
                bucket.append(np.r_[p[i], v[i], w[i]])
    return np.split(np.vstack(buckets), 3, axis=1)


def make(binary, split, output, workers):
    legacy = six.ROOT / "research/return_planner/dual_causal"
    old = json.loads((legacy / split / "summary.json").read_text())
    heldout = old["split"] == "heldout"
    rows, family, _, p, v, w, _, _ = launches(
        old["candidates_per_family"], old["seed"], old["split"], old["boundary"]
    )
    tracks, truth, incoming = camera_tracks(p, v, w, 1.0, old["seed"] + 1)
    with np.load(legacy / split / "packets.npz") as z:
        np.testing.assert_array_equal(rows, z["rows"])
        np.testing.assert_allclose(truth, z["truth"], atol=1e-9)
        match = z["match"].copy()
    with np.load(six.BASE / "physical_tuple_bank.npz") as z:
        base_size = len(z["target_position_offset"])
    extra = np.zeros(len(rows), dtype=bool)
    if not old["boundary"]:
        edge_seed = 10037 if heldout else 10017
        count = 128 if heldout else 384
        ep, ev, ew = edge_launches(count, edge_seed)
        etracks, et, ein = camera_tracks(ep, ev, ew, 1.0, edge_seed + 1)
        extra = np.r_[extra, np.ones(count, dtype=bool)]
        rows = np.r_[rows, base_size + (384 if heldout else 0) + np.arange(count)]
        family = np.r_[family, np.full(count, 3)]
        tracks, truth, incoming = (
            np.concatenate(pair)
            for pair in ((tracks, etracks), (truth, et), (incoming, ein))
        )
        match = np.r_[match, np.ones(count, dtype=bool)]
    # All continuous questions use the same physical return solver for scoring.
    # The separate camera replay below receives only timestamps and noisy positions.
    scoring = np.ascontiguousarray(
        np.column_stack((truth[match, 1:], incoming[match])), dtype=np.float64
    )
    result = subprocess.run(
        replay_command(binary, "score-truth"),
        input=scoring.tobytes(),
        stdout=subprocess.PIPE,
        check=True,
    )
    commands = np.frombuffer(result.stdout, np.float64).reshape(len(scoring), 4)
    velocity = np.zeros((len(rows), 3), dtype=np.float64)
    velocity[match] = commands[:, 1:]
    match[match] = (commands[:, 0] == 1) & np.isfinite(commands[:, 1:]).all(axis=1)
    mode = (
        "late-stream-ft48-spin" if split == "heldout_late" else "first-valid-ft48-spin"
    )
    with ThreadPoolExecutor(workers) as pool:
        packets = list(pool.map(lambda xyz: native(binary, xyz, mode), tracks))
    directory = output / split
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        directory / "packets.npz",
        rows=rows,
        family=family,
        truth=truth,
        incoming=incoming,
        match=match,
        target_velocity=velocity,
        edge_generated=extra,
        offsets=np.r_[0, np.cumsum([len(cmd) for cmd in packets])],
        packets=np.concatenate(packets),
    )
    print(
        split,
        mode,
        "matched:",
        int(match.sum()),
        "new edge:",
        int((match & extra).sum()),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument(
        "split", choices=("train", "train_boundary", "heldout", "heldout_late")
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    make(args.binary.resolve(), args.split, six.ASSETS / "flights", args.workers)
