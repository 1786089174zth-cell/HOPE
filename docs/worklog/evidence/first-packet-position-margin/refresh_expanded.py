"""Refresh only previously packaged s17 rows whose first receipt moves. Never refit IK."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

pkg = Path(__file__).resolve().parents[4] / "hope_training/supermimic_hope"
sys.path[:0] = [str(pkg), str(pkg / "tools/real")]
from supermimic_hope.core import mixed_six
from supermimic_hope.core.causal_stream import FIRST_PACKET_POSITION_MARGIN_M
from supermimic_hope.core.verified_strokes import StrokeSelector
from package_six_flights import DT, assemble, pack
from supermimic_hope.core.expanded_flights import file_sha as sha


def process(path):
    with np.load(path) as src:
        row, packets, offsets = (src[k] for k in ("row", "packets", "offset"))
    assert hashlib.sha256(packets.tobytes()).hexdigest() == digests[int(path.stem)]
    indices = order[np.searchsorted(data["row"][order], row)]
    np.testing.assert_array_equal(data["row"][indices], row)
    lanes = np.repeat(np.arange(len(row)), np.diff(offsets))
    valid = packets[:, 13] == 1
    events, lanes = packets[valid], lanes[valid]
    ticks = np.ceil((events[:, 0] + cfg["solve_s"] + cfg["transport_s"]) / DT - 1e-8).astype(int)
    # Only the last solved packet arriving on a control tick enters timeline().
    keep = np.r_[(lanes[1:] != lanes[:-1]) | (ticks[1:] != ticks[:-1]), True]
    events, lanes, ticks = events[keep], lanes[keep], ticks[keep]
    y, z = events[:, 6] - cfg["home_y"], events[:, 7] + cfg["table_z"]
    side = (y > cfg["split_y"]).astype(int)
    bounds = np.asarray(cfg["position_support"])[side]
    speed = np.asarray(cfg["velocity_support"])[side]
    ok = (
        (ticks * DT < events[:, 4])
        & (events[:, 14:17] >= speed[:, ::2] - 0.30).all(1)
        & (events[:, 14:17] <= speed[:, 1::2] + 0.30).all(1)
    )

    def first(margin):
        accepted = (
            ok
            & (y >= bounds[:, 2] - margin)
            & (y <= bounds[:, 3] + margin)
            & (z >= bounds[:, 4] - margin)
            & (z <= bounds[:, 5] + margin)
        )
        out = np.full(len(row), 10000)
        np.minimum.at(out, lanes[accepted], ticks[accepted])
        return out

    baseline = first(0.0)
    np.testing.assert_array_equal(
        baseline, np.rint((data["arrival"][indices] - data["notice"][indices]) / DT)
    )
    changed = np.flatnonzero(first(FIRST_PACKET_POSITION_MARGIN_M) < baseline)
    out = {k: v[indices] for k, v in data.items()}
    counters = dict(
        source_packaged=len(row),
        earlier_first=len(changed),
        no_public_lock=0,
        locked_without_teacher=0,
    )
    if len(changed):
        ix = indices[changed]
        selected = [packets[offsets[i] : offsets[i + 1]] for i in changed]
        positive = np.ones(len(ix), bool)
        truth = np.zeros((len(ix), 4))
        truth[:, 0] = data["arrival"][ix]
        flight = dict(
            rows=row[changed],
            match=positive,
            physical=positive,
            score_ok=positive,
            truth=truth,
            incoming=data["incoming"][ix],
            target_velocity=data["cmd"][ix],
            parent=data["parent"][ix],
            packets=np.concatenate(selected),
            offsets=np.cumsum([0] + [len(p) for p in selected]),
        )
        params = data["parameters"][ix]
        ik = dict(row=row[changed], parameters=params, stage=12 * np.isfinite(params).all(2))
        updated = pack(flight, ik, selector, cfg, [], 0)
        kept = np.isin(row[changed], updated["row"])
        np.testing.assert_array_equal(row[changed][kept], updated["row"])
        for key in ("tables", "notice", "locks", "codes", "first_side", "revision"):
            out[key][changed[kept]] = updated[key]
        for k in ("locked_without_teacher", "no_public_lock"):
            counters[k] = json.loads(str(updated["counters"]))[k]
        drop = changed[~kept]
        out = {k: np.delete(v, drop, axis=0) for k, v in out.items()}
    np.savez(staging / path.name, **out, counters=json.dumps(counters))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "packets", "packet_hashes", "staging", "destination"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    staging = args.staging
    staging.mkdir(exist_ok=False)
    meta = json.loads((args.source / "manifest.json").read_text())
    if (
        sha(args.source / "manifest.json")
        != "d5b5a7638e6620192495c411094411bfb2970e880660beddc418da1c4a0acaad"
    ):
        raise ValueError("Expected the published seed-17 source bank")
    data = {}
    for k, digest in meta["sha256"].items():
        path = args.source / (k + ".npy")
        assert sha(path) == digest
        data[k] = np.load(path, mmap_mode="r")
    order = data["row"].argsort()
    cfg = json.loads((mixed_six.ASSETS / "contract_v2.json").read_text())
    selector = StrokeSelector(meta["selector_sha256"])
    with args.packet_hashes.open() as f:
        digests = [r["release_native_sha256"] for r in csv.DictReader(f)]
    paths = sorted(args.packets.glob("[0-9]*.npz"))
    assert len(paths) == len(digests)
    with ProcessPoolExecutor(args.workers) as ex:
        list(ex.map(process, paths))
    assemble(
        [staging / p.name for p in paths],
        args.destination,
        {**meta["stages"], "source_bank": sha(args.source / "manifest.json")},
        meta["selector_sha256"],
    )
