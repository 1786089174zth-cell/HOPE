"""Build train-only continuous Planner replays from every qualified physical launch."""
import argparse
import hashlib
import json
import os
import struct
import subprocess
import time
from pathlib import Path

import numpy as np

import causal_bank as causal


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_shard(path, **arrays):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(temp, path)


def pack_replays(binary, tracks):
    data = np.empty((*tracks.shape[:2], 4), "<f8")
    data[:, :, 0] = np.arange(tracks.shape[1]) / 300
    data[:, :, 1:] = tracks
    prefix = struct.pack("<II", *tracks.shape[:2])
    cmd = causal.replay_command(binary, "first-valid-ft48-spin")
    result = subprocess.run([*cmd, "--batch"], input=prefix + data.tobytes(),
                            capture_output=True, check=True)
    offset = 0
    packets = []
    for _ in tracks:
        count, = struct.unpack_from("<I", result.stdout, offset)
        offset += 4
        packets.append(np.frombuffer(result.stdout, "<f8", count * 17, offset).reshape(-1, 17))
        offset += count * 17 * 8
    if offset != len(result.stdout):
        raise ValueError("Malformed native Planner output")
    return packets


def build_shard(binary, rows, family, target, initial, velocity, spin, parents, seed, pilot=False):
    tracks, truth, incoming, net, bounces = causal.camera_tracks(initial, velocity, spin, 1., seed, audit_flight=True)
    residual = np.linalg.norm(truth[:, 2:] - [causal.HOME_Y, -causal.TOP] - target[:, 1:], axis=1)
    match = np.isfinite(truth).all(1) & np.isfinite(incoming).all(1) & (truth[:, 3] >= .02) & (residual <= .03)
    physical = match & (net > .1525 + .02) & (bounces == 1)
    command = np.zeros((len(rows), 3))
    score_ok = np.zeros(len(rows), bool)
    if physical.any():
        scoring = np.ascontiguousarray(np.column_stack((truth[physical, 1:], incoming[physical])), dtype="<f8")
        scored = subprocess.run(causal.replay_command(binary, "score-truth"), input=scoring.tobytes(),
                                stdout=subprocess.PIPE, check=True)
        solved = np.frombuffer(scored.stdout, "<f8").reshape(len(scoring), 4)
        command[physical] = solved[:, 1:]
        score_ok[physical] = (solved[:, 0] == 1) & np.isfinite(solved[:, 1:]).all(1)
    events = pack_replays(binary, tracks)
    if pilot:
        for i in np.unique(np.linspace(0, len(rows)-1, min(6, len(rows)), dtype=int)):
            one = causal.native(binary, tracks[i], "first-valid-ft48-spin")
            np.testing.assert_array_equal(events[i], one)
    before = []
    for packets, end in zip(events, truth[:, 0]):
        arrived = np.ceil((packets[:, 0] + .035) / .02 - 1e-8) * .02
        before.append(((packets[:, 13] == 1) & (arrived < end) & (arrived < packets[:, 4])).sum())
    return dict(rows=rows, parent=parents, family=family, truth=truth, incoming=incoming,
                target_velocity=command, residual=residual, net_height=net, home_bounces=bounces,
                reference_match=match, physical=physical, score_ok=score_ok,
                before_contact=np.array(before, np.int16), match=score_ok & (np.array(before) > 0),
                offsets=np.r_[0, np.cumsum([len(x) for x in events])], packets=np.concatenate(events))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--chunk", type=int, default=512)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows, family, target, initial, velocity, spin, _, _ = causal.launches(None, args.seed, "train")
    with np.load(causal.ASSETS / "physical_tuple_bank.npz") as b:
        parents = b["physics_parent_row"][rows]
    if ((parents * 2654435761 % 4294967296) % 5 == 0).any():
        raise ValueError("Evaluation parent in training split")
    perm = np.random.default_rng(args.seed).permutation(len(rows))
    manifest = dict(candidates=len(rows), parents=len(np.unique(parents)), seed=args.seed, chunk=args.chunk,
                    physical_sha=sha(causal.ASSETS / "physical_tuple_bank.npz"),
                    adapter_sha=sha(causal.ASSETS / "reference_adapter.npz"), binary_sha=sha(args.binary),
                    configs={p.name: sha(p) for p in [*causal.replay_command(args.binary, "")[1:5],
                                                       causal.ASSETS / "ball_physics.yaml"]},
                    generator=sha(__file__), physics_code=sha(causal.__file__), numpy=np.__version__,
                    permutation_sha=hashlib.sha256(rows[perm].astype("<i8").tobytes()).hexdigest())
    context = args.output / "manifest.json"
    if context.exists() and json.loads(context.read_text()) != manifest:
        raise ValueError("Replay context changed. Use a different output directory.")
    context.write_text(json.dumps(manifest, indent=2))
    print("train candidates", len(rows), "parents", manifest["parents"], flush=True)
    for number, start in enumerate(range(0, len(rows), args.chunk)):
        ids = perm[start:start + args.chunk]
        path = args.output / f"flight-{number:05d}.npz"
        if path.exists():
            with np.load(path) as z:
                np.testing.assert_array_equal(z["rows"], rows[ids])
            continue
        tick = time.perf_counter()
        part = build_shard(args.binary, rows[ids], family[ids], target[ids], initial[ids], velocity[ids],
                           spin[ids], parents[ids], [args.seed, number, 1], pilot=number == 0)
        save_shard(path, **part)
        print(number, "rows", len(ids), "physics", int(part["physical"].sum()), "usable packets",
              int(part["match"].sum()), "seconds", round(time.perf_counter()-tick, 2), flush=True)


if __name__ == "__main__":
    main()
