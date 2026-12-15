"""Generate physical launches and replay the causal C++ predictor separately from truth."""

import argparse
import struct
import subprocess
import time
from pathlib import Path

import numpy as np

CONFIG = Path(__file__).resolve().parents[4] / "hope_ws/src/hope_planner_cpp/config"


def generate(out, number, n):
    home = -0.4225 if number % 4 == 3 else -0.7625
    group = (0, 1, 2, 0, 1, 3, 0, 1, 2, 0, 1, 3)[number % 12]
    if 42 <= number < 50:  # top up bins after physical/IK rejection
        group = (0, 2, 2, 0, 1, 2, 2, 2)[number - 42]
    noise = (0.0, 0.0005, 0.001)[(number // 4 + number) % 3]
    delay = (0.008, 0.016, 0.035, 0.008, 0.023)[number % 5]
    start = 721201700 + 8192 * number
    data = subprocess.check_output([out / "launch", str(start), str(n), str(group), str(home), str(noise)])
    x = np.frombuffer(data, "<f8").reshape(n, -1)
    source = np.flatnonzero(np.isfinite(x[:, 9]))
    x = x[source]
    cmd = [
        out / "replay",
        CONFIG / "return_physics.yaml",
        CONFIG / "ball_physics_ppq004_20261020.yaml",
        CONFIG / "model21800_flight_packetizer.yaml",
        out / "receiver.yaml",
        "0.",
        "2.2",
        ".35",
    ]
    score = subprocess.check_output(cmd + ["score-truth"], input=x[:, 10:19].tobytes())
    targets = np.frombuffer(score, "<f8").reshape(-1, 4)
    data = np.empty((len(x), 250, 4), "<f8")
    data[:, :, 0] = np.arange(250) / 250
    data[:, :, 1:] = x[:, 19:].reshape(len(x), 250, 3)
    stream = subprocess.check_output(
        cmd + ["first-valid-ft48-spin", "--batch"], input=struct.pack("<II", len(x), 250) + data.tobytes()
    )
    offset, events = 0, []
    for _ in x:
        (size,) = struct.unpack_from("<I", stream, offset)
        events.append(np.frombuffer(stream, "<f8", size * 17, offset + 4).reshape(-1, 17))
        offset += 4 + size * 136
    assert offset == len(stream)
    tmp = out / f"shard-{number:03d}.tmp.npz"
    np.savez(
        tmp,
        launch=x[:, :9],
        source=start + source,
        home=home,
        noise=noise,
        delay=delay,
        truth=x[:, 9:13],
        incoming=x[:, 13:19],
        targets=targets,
        packets=np.concatenate(events),
        offsets=np.r_[0, np.cumsum([len(e) for e in events])],
    )
    tmp.replace(out / f"shard-{number:03d}.npz")
    print(number, group, home, len(x), int(targets[:, 0].sum()), len(stream), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--shards", type=int, default=50)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--size", type=int, default=4096)
    args = ap.parse_args()
    original = (CONFIG / "model21800_hardware.yaml").read_text()
    (args.out / "receiver.yaml").write_text(
        original.replace(
            "    batch_estimator_min_samples: 24", "    batch_estimator_min_samples: 20\n    ft48_v12: true"
        ).replace("    batch_estimator_min_span_s: 0.08", "    batch_estimator_min_span_s: 0.072")
    )
    now = time.time()
    for number in range(args.start, args.shards):
        generate(args.out, number, args.size)
        print(round(time.time() - now, 2), flush=True)
