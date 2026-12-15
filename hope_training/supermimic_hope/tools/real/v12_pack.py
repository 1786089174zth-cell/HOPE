"""Independent causal replays for three ready poses. No future input to timeline()."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from package_six_flights import (
    DT,
    STRIKE_FRAME,
    StrokeSelector,
    replay_revision_info,
    six,
    timeline,
)
from supermimic_hope.core.ft48_v11 import receiver


def pack(path, selector):
    with np.load(path) as d:
        home, delay = float(d["home"]), float(d["delay"])
        cfg = receiver(json.loads((six.ASSETS / "contract_v2.json").read_text()))
        cfg.update(home_y=home, solve_s=0.005, transport_s=delay - 0.005, smooth_forehands=True, reachable=True)
        packets, offsets, truth, targets = d["packets"], d["offsets"], d["truth"], d["targets"]
        routes = selector.packet_routes(packets, cfg)
        ids, codes, tables, notices, locks = [], [], [], [], []
        for i in np.flatnonzero(targets[:, 0] == 1):
            sl = slice(offsets[i], offsets[i + 1])
            wire = packets[sl]
            valid = wire[:, 13] == 1
            if not valid.any():
                continue
            strike = int(np.rint(truth[i, 0] / DT))
            revisions = replay_revision_info(wire, cfg, DT)
            poses = np.stack(
                [
                    timeline(
                        wire[valid],
                        cfg,
                        ticks=strike + 1,
                        pose=p,
                        early_prepare=True,
                        routes=routes[sl][valid],
                        **revisions,
                    )
                    for p in range(3)
                ]
            )
            if not (poses[:, -1, 10] > 0).all():
                continue
            seen = np.argmax(poses[:, :, 9] > 0, axis=1)
            lead = truth[i, 0] - seen * DT
            if lead.min() <= 0 or not (seen == seen[0]).all():
                continue
            ids.append(i)
            codes.append(poses[:, -1, 10] - 1)
            locks.append(truth[i, 0] - np.argmax(poses[:, :, 8] > 0, axis=1) * DT)
            notices.append(lead[0])
            pad = np.zeros((3, STRIKE_FRAME + 1, 12), np.float32)
            width = min(strike, STRIKE_FRAME) + 1
            pad[:, :width] = poses[:, ::-1][:, :width]
            pad[:, :, 6] -= strike * DT
            tables.append(pad)
        ids = np.asarray(ids, dtype=int)
        t = truth[ids, 0]
        tables = np.stack(tables)
        poses = tables[:, 0, ::-1]
        seen = np.argmax(poses[:, :, 9] > 0, axis=1)
        sign = np.where(poses[np.arange(len(ids)), seen, 11].astype(int) % 2, 1, -1)
        sides = poses[:, :, 1] <= cfg["split_y"]
        revision = ((sides != sides[np.arange(len(ids)), seen, None]) & (poses[:, :, 9] > 0)).any(1)
        return {
            "row": d["source"][ids],
            "parent": d["source"][ids],
            "pos": np.column_stack(
                (np.full(len(ids), 0.58), truth[ids, 2] - home, truth[ids, 3] + 0.76)
            ).astype("f4"),
            "incoming": d["incoming"][ids].astype("f4"),
            "cmd": targets[ids, 1:].astype("f4"),
            "arrival": t.astype("f4"),
            "contact_offset": (t - np.rint(t / DT) * DT).astype("f4"),
            "start": (np.minimum(STRIKE_FRAME, np.rint(t / DT)) * DT).astype("f4"),
            "notice": np.asarray(notices, "f4"),
            "locks": np.asarray(locks, "f4"),
            "codes": np.asarray(codes, "i1"),
            "first_side": sign.astype("i1"),
            "revision": revision,
            "tables": tables,
            "center": np.full(len(ids), -0.7625 - home, "f4"),
        }


if __name__ == "__main__":
    os.environ.update(HOPE_EXPERIMENT_TWO_PACKET="1", HOPE_COHERENT_TWO_PACKET="1")
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--shards", type=int, default=50)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    recipe = json.loads((Path(__file__).resolve().parents[2] / "configs/ft48_v11_fresh_s17.json").read_text())
    selector = StrokeSelector(recipe["task"]["verified_selector_sha256"], v11=True)
    for num in range(args.worker, args.shards, args.workers):
        dest = args.out / f"poses-{num:03d}.npz"
        if dest.exists():
            continue
        path = args.out / f"shard-{num:03d}.npz"
        for _ in range(600):
            if path.exists():
                break
            time.sleep(1)
        now = time.time()
        result = pack(path, selector)
        tmp = dest.with_suffix(".tmp.npz")
        np.savez(tmp, **result)
        tmp.replace(dest)
        print(
            num,
            len(result["row"]),
            np.bincount(result["codes"][:, 0], minlength=6),
            round(time.time() - now, 2),
            flush=True,
        )
