"""Cross-check the command against the tensor actually appended to actor history."""

import argparse
import csv
from pathlib import Path
import numpy as np
from analyze import read_npz, save_csv

p = argparse.ArgumentParser(__doc__)
p.add_argument("root", type=Path)
p.add_argument("--capture-suffix", default="")
args = p.parse_args()
root = args.root
with (root / "results/by_attempt.csv").open() as f:
    attempts = {int(r["attempt"]): r for r in csv.DictReader(f)}
result = []
focus = []
for ap in sorted((root / "A").glob("*.npz")):
    arms = []
    for arm in "AB":
        origin = root / arm / ap.name
        z = read_npz(root / (arm + args.capture_suffix) / ap.name)
        if args.capture_suffix:
            nominal = read_npz(origin)
            for key in nominal:
                np.testing.assert_array_equal(
                    nominal[key], z[key], err_msg=f"{ap.name} {arm} {key}"
                )
        arms.append(z)
    a, b = arms
    for j, i in enumerate(a["attempt"]):
        r = attempts[i]
        encoded = np.flatnonzero(np.any(a["obs_goal"][j] != b["obs_goal"][j], axis=1))
        world = np.flatnonzero(np.any(a["goal_world"][j] != b["goal_world"][j], axis=1))
        assert (
            len(world) == 0
            if not len(encoded)
            else len(world) > 0 and world[0] == encoded[0]
        )
        anchor = int(r["anchor_ms"])
        first = (int(encoded[0]) - 60) * 20 + anchor if len(encoded) else ""
        assert str(first) == r["first_actor_change_ms"]
        result.append(
            dict(attempt=i, question=r["question"], first_changed_actor_input_ms=first)
        )
        if int(r["question"]) in (832916, 592009):
            for k in range(66):
                for arm, z in zip("AB", arms):
                    pub = z["public"][j, k]
                    g = z["goal_world"][j, k]
                    ms = anchor + (k - 60) * 20
                    row = dict(
                        question=r["question"],
                        arm=arm,
                        actor_index=k,
                        launch_ms=ms,
                        visible=int(pub[9]),
                        hand=int(pub[8]),
                        action=int(pub[10]),
                        world_target_x=g[0],
                        world_target_y=g[1],
                        world_target_z=g[2],
                        world_target_vx=g[3],
                        world_target_vy=g[4],
                        world_target_vz=g[5],
                        absolute_hit_ms=ms + 1000 * g[6] if pub[9] else "",
                    )
                    row.update(
                        {
                            f"input_{ix}": v
                            for ix, v in enumerate(z["obs_goal"][j, k], start=103)
                        }
                    )
                    focus.append(row)
assert len(result) == 852
save_csv(root / "results/actor_input_check.csv", result)
save_csv(root / "results/examples_actor_frames.csv", focus)
print("actor goal tensor matches receiver change tick for all", len(result), "attempts")
