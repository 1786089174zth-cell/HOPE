"""Stream-check the packaged train rows against both native Planners in the original noise lanes."""

import argparse
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np

pkg = Path(__file__).resolve().parents[4] / "hope_training/supermimic_hope"
sys.path[:0] = [str(pkg), str(pkg / "tools/real")]
import causal_bank
from expand_six_flights import pack_replays
from supermimic_hope.core import mixed_six


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("bank", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--shard", type=int, default=None, help="Check only this 512-candidate shard"
    )
    args = parser.parse_args()
    rows, _, _, pos, vel, spin, _, _ = causal_bank.launches(None, 17, "train")
    perm = np.random.default_rng(17).permutation(len(rows))
    digest = hashlib.sha256(rows[perm].astype("<i8").tobytes()).hexdigest()
    assert digest == "90a43a0bb4806db1ca0b52cfb9ee6579eddf4bef19882dbb27a29f03d07de04f"
    with np.load(mixed_six.FT48) as ft:
        offset = len(ft["qualified"])
    members = np.load(args.bank / "row.npy")
    arrival = np.load(args.bank / "arrival.npy")
    incoming = np.load(args.bank / "incoming.npy")
    order = members.argsort()
    shards = range((len(perm) + 511) // 512) if args.shard is None else [args.shard]
    total = 0
    with args.out.open("x", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(("shard", "rows", "old_native_sha256", "release_native_sha256"))
        for shard in shards:
            ids = perm[512 * shard : 512 * (shard + 1)]
            # Keep all original lanes until AFTER adding camera noise.
            cam, truth, inc = causal_bank.camera_tracks(
                pos[ids], vel[ids], spin[ids], 1.0, [17, shard, 1]
            )
            include = np.isin(rows[ids] + offset, members)
            selected = rows[ids[include]] + offset
            stored = order[np.searchsorted(members[order], selected)]
            np.testing.assert_allclose(
                truth[include, 0], arrival[stored], rtol=0, atol=1e-6
            )
            np.testing.assert_allclose(
                inc[include], incoming[stored], rtol=1e-6, atol=2e-5
            )
            digests = []
            for binary in (args.old, args.new):
                packets = pack_replays(binary.resolve(), cam[include])
                h = hashlib.sha256()
                for flight in packets:
                    h.update(flight.tobytes())
                digests.append(h.hexdigest())
            writer.writerow([shard, len(selected), *digests])
            assert digests[0] == digests[1], (
                f"Changed packaged packets in shard {shard}"
            )
            total += len(selected)
    if args.shard is None:
        assert total == len(members) == 158291


if __name__ == "__main__":
    main()
