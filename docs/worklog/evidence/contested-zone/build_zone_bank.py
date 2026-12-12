"""Repack the seed-17 expanded flights with the forced-backhand zone (parallel shards, then the packager's own main).

    HOPE_EXPERIMENT_TWO_PACKET=1 HOPE_COHERENT_TWO_PACKET=1 \
    python build_zone_bank.py <repo> <raw run: flights/ + ik/> <new output dir> Y_LO Y_HI Z_MIN

Same as coherent-fresh-20261209/build_parallel.py, plus the zone. The final publish step re-verifies every shard.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

repo, raw, out = map(Path, sys.argv[1:4])
zone = [float(v) for v in sys.argv[4:7]]
sys.path.insert(0, str(repo / "hope_training/supermimic_hope/tools/real"))
from package_six_flights import pack, main as publish, TREE, sha, six, save_shard, StrokeSelector  # noqa: E402


def init():
    global cfg, old, offset, selector
    cfg = json.loads((six.ASSETS / "contract_v2.json").read_text())
    with np.load(six.FT48) as ft:
        offset = len(ft["qualified"])
    streams = []
    for group in ("train", "train_boundary", "heldout"):
        with six.flight_archive(group) as table:
            streams.extend(table["rows"][table["match"]] + offset)
    old = np.unique(streams)
    selector = StrokeSelector(sha(TREE), zone)


def worker(i):
    f, ik, output = (raw / "flights" / f"flight-{i:05d}.npz", raw / "ik" / f"ik-{i:05d}.npz",
                     out / "packing" / f"pack-{i:05d}.npz")
    fs, isk = sha(f), sha(ik)
    with np.load(f) as z, np.load(ik) as k:
        assert str(k["flight_sha"]) == fs
        data = pack(z, k, selector, cfg, old, offset)
    save_shard(output, **data, backhand_zone=np.array(zone, np.float64), flight_sha=np.array(fs), ik_sha=np.array(isk))
    return len(data["row"])


if __name__ == "__main__":
    meta = json.loads((raw / "flights/manifest.json").read_text())
    (out / "packing").mkdir(parents=True, exist_ok=False)
    n = (meta["candidates"] + meta["chunk"] - 1) // meta["chunk"]
    with ProcessPoolExecutor(6, initializer=init) as pool:
        for i, rows in enumerate(pool.map(worker, range(n)), 1):
            if i % 40 == 0:
                print("completed shards:", i, "/", n, flush=True)
    sys.argv = ["package_six_flights.py", str(raw), "--output", str(out), "--backhand-zone", *map(str, zone)]
    publish()
