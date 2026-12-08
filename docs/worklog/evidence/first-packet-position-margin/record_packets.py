"""Recreate missing seed-17 native packet shards from the original camera stream, verifying every digest."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
import sys
import numpy as np

pkg = Path(__file__).resolve().parents[4] / "hope_training/supermimic_hope"
sys.path[:0] = [str(pkg), str(pkg / "tools/real")]
from supermimic_hope.core import mixed_six
from causal_bank import launches, camera_tracks
from expand_six_flights import pack_replays, save_shard


def record(shard):
    path = args.output / f"{shard:04d}.npz"
    indices = permutation[512 * shard : 512 * (shard + 1)]
    rows = raw[indices] + offset
    keep = np.isin(rows, members)
    if path.exists():
        with np.load(path) as cached:
            np.testing.assert_array_equal(cached["row"], rows[keep])
            assert hashlib.sha256(cached["packets"].tobytes()).hexdigest() == hashes[shard]
        return
    cam, _, _ = camera_tracks(pos[indices], vel[indices], spin[indices], 1.0, [17, shard, 1])
    packets = pack_replays(args.planner.resolve(), cam[keep])
    joined = np.concatenate(packets)
    assert hashlib.sha256(joined.tobytes()).hexdigest() == hashes[shard]
    save_shard(
        path, row=rows[keep], offset=np.cumsum([0] + [len(p) for p in packets]), packets=joined
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("planner", "source_bank", "packet_hashes", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    with args.packet_hashes.open() as f:
        hashes = [r["release_native_sha256"] for r in csv.DictReader(f)]
    raw, _, _, pos, vel, spin, _, _ = launches(None, 17, "train")
    permutation = np.random.default_rng(17).permutation(len(raw))
    assert (
        hashlib.sha256(raw[permutation].astype("<i8").tobytes()).hexdigest()
        == "90a43a0bb4806db1ca0b52cfb9ee6579eddf4bef19882dbb27a29f03d07de04f"
    )
    with np.load(mixed_six.FT48) as ft:
        offset = len(ft["qualified"])
    members = np.load(args.source_bank / "row.npy")
    with ProcessPoolExecutor(args.workers) as executor:
        list(executor.map(record, range(len(hashes))))
