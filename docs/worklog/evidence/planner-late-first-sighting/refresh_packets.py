"""Reconstruct the four flight archives and their index in a new output directory."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("baseline_repo", type=Path)
parser.add_argument("old_binary", type=Path)
parser.add_argument("new_binary", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--workers", type=int, default=6)
args = parser.parse_args()
pkg = Path(__file__).resolve().parents[4] / "hope_training/supermimic_hope"
sys.path[:0] = [str(pkg), str(pkg / "tools/real")]
from build_six_flights import make
from expand_six_flights import save_shard

old_assets = (
    args.baseline_repo / "hope_training/whole_body_tracking/assets/mixed_six_ft48"
)
contract = json.loads((old_assets / "contract.json").read_text())
args.out.mkdir(parents=True, exist_ok=False)
with tempfile.TemporaryDirectory(dir=args.out) as scratch:
    for split in ("heldout", "train", "train_boundary", "heldout_late"):
        before = old_assets / "flights" / split / "packets.npz"
        assert (
            hashlib.sha256(before.read_bytes()).hexdigest()
            == contract["flight_sha256"][split]
        )
        with np.load(before) as source:
            archived = dict(source)

        def regenerate(binary, dest):
            make(binary.resolve(), split, dest, args.workers)
            with np.load(dest / split / "packets.npz") as src:
                for key in ("rows", "match", "family", "edge_generated"):
                    np.testing.assert_array_equal(src[key], archived[key])
                for key in ("truth", "incoming", "target_velocity"):
                    np.testing.assert_allclose(
                        src[key], archived[key], atol=1e-8, rtol=1e-8
                    )
                return np.split(src["packets"], src["offsets"][1:-1])

        old = regenerate(args.old_binary, Path(scratch) / "old")
        new = regenerate(args.new_binary, Path(scratch) / "new")
        original = np.split(archived["packets"], archived["offsets"][1:-1])
        packets = []
        for ref, a, b in zip(original, old, new, strict=True):
            np.testing.assert_allclose(ref, a, atol=1e-8, rtol=1e-8)
            packets.append(ref if np.array_equal(a, b, equal_nan=True) else b)
        archived.update(
            packets=np.concatenate(packets),
            offsets=np.r_[0, np.cumsum(list(map(len, packets)))],
        )
        target = args.out / "flights" / split / "packets.npz"
        target.parent.mkdir(parents=True)
        save_shard(target, **archived)
        contract["flight_sha256"][split] = hashlib.sha256(
            target.read_bytes()
        ).hexdigest()
(args.out / "contract.json").write_text(
    json.dumps(contract, indent=2, ensure_ascii=False) + "\n"
)
