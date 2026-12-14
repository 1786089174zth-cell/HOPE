"""Encode a V11 packet replay against the shipped V8 bank (no new LFS archive)."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def build(base, replay, output):
    meta = json.loads((replay / "manifest.json").read_bytes())
    if meta["stages"]["receiver"] != "v11":
        raise ValueError("Expected package_six_flights --v11 output")
    rows = np.load(replay / "row.npy")
    _, old, new = np.intersect1d(np.load(base / "row.npy"), rows, return_indices=True)
    take = np.full(len(rows), -1, np.int32)
    take[new] = old
    data = dict(take=take, base=hashlib.sha256((base/"manifest.json").read_bytes()).hexdigest())
    for name in meta["sha256"]:
        src, dst = (np.load(d / (name + ".npy"), mmap_mode="r") for d in (base, replay))
        if src.dtype != dst.dtype or src.shape[1:] != dst.shape[1:]:
            raise ValueError(name)
        # Store only changed scalars, including all fields for newly eligible rows.
        indices = []
        for start in range(0, len(rows), 1024):
            chunk = take[start:start+1024]
            block = dst[start:start+len(chunk)]
            changed = src[chunk].view("V%d" % src.itemsize) != block.view("V%d" % dst.itemsize)
            changed[chunk < 0] = True
            indices.append(np.flatnonzero(changed) + start * block[0].size)
        index = np.concatenate(indices)
        data[name + "_index"] = index.astype(np.int32)
        data[name] = dst.reshape(-1)[index]
        data[name + "_sha"] = hashlib.sha256(memoryview(dst).cast("B")).hexdigest()
    np.savez_compressed(output, **data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "replay", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    build(args.base, args.replay, args.output)
