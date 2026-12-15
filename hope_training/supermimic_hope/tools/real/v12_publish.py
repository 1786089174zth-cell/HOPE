"""Lossless export of verified V12 replays, isolated by launch family before sampling."""

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def publish(src, out, total):
    out.mkdir(exist_ok=True, parents=True)
    fixed = out / "v12_fixed.npz"
    shutil.copyfile(src / "fixed.npz", fixed)
    manifest = {"version": 1, "fixed": sha(fixed), "files": {}, "splits": {}, "rejected": {}}
    keys = (
        "row",
        "parent",
        "pos",
        "cmd",
        "incoming",
        "arrival",
        "contact_offset",
        "start",
        "notice",
        "locks",
        "codes",
        "first_side",
        "revision",
        "center",
    )
    for start in range(0, total, 6):
        label = f"v12_{start // 6:02d}.npz"
        parts = []
        for j in range(start, min(start + 6, total)):
            path = src / f"ik-{j:03d}.npz"
            for _ in range(900):
                if path.is_file():
                    break
                time.sleep(1)
            with np.load(path) as z, np.load(src / f"poses-{j:03d}.npz") as raw:
                np.testing.assert_array_equal(z["row"], raw["row"])
                ok = z["ok"]
                table = raw["tables"][ok]
                codes = raw["codes"][ok]
                prm = z["params"][ok]
                available = np.isfinite(prm).all(2)
                assert np.take_along_axis(available, codes.astype(int), axis=1).all()
                part = {k: raw[k][ok] for k in keys}
                part["available"] = available
                part["params"] = prm[available]
                # Store only changes when walking backwards through the public timeline.
                change = np.ones(table.shape[:3], bool)
                change[:, :, 1:] = (table[:, :, 1:] != table[:, :, :-1]).any(-1)
                part["change"] = np.packbits(change, axis=-1)
                part["events"] = table[change]
                parts.append(part)
                manifest["rejected"][j] = [len(ok), int((~ok).sum())]
        arrays = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        file = out / label
        np.savez_compressed(file, **arrays)
        manifest["files"][label] = sha(file)
        m = arrays
        hold = (m["parent"] * 2654435761 % 2**32) % 5 == 0
        z = m["pos"][:, 2]
        group = np.where(
            z < 1, 2, np.where(np.linalg.norm(m["incoming"][:, :3], axis=1) < 4, 3, np.where(z < 1.2, 0, 1))
        )
        for split, mask in [("train", ~hold), ("heldout", hold)]:
            report = manifest["splits"].setdefault(split, {"groups": [0] * 4, "center": 0, "short": 0})
            report["groups"] = (np.bincount(group[mask], minlength=4) + report["groups"]).tolist()
            report["center"] += int((m["center"][mask] == 0).sum())
            report["short"] += int((m["notice"][mask] < 0.30).sum())
        print(label, file.stat().st_size, manifest["splits"], flush=True)
    (out / "v12_bank.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--shards", type=int, default=50)
    args = ap.parse_args()
    publish(args.src, args.out, args.shards)
