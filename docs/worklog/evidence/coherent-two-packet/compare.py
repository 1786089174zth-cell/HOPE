"""Compare two frozen, seed-17 continuous evaluations in their original attempt order."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def compare(before, after, destination):
    old_report, new_report = [json.loads((p / "summary.json").read_text()) for p in (before, after)]
    for key in ("iteration", "sha256", "actor", "seed", "physics", "scorer"):
        assert old_report[key] == new_report[key], key
    batch_names = [p.name for p in sorted(before.glob("continuous-*.npz"))]
    assert batch_names == [p.name for p in sorted(after.glob("continuous-*.npz"))]
    rows = []
    for name in batch_names:
        with np.load(before / name) as old, np.load(after / name) as new:
            for key in ("row", "attempt", "initial", "family", "pose", "code", "center", "vin", "spin", "offset", "lead"):
                np.testing.assert_array_equal(old[key], new[key], err_msg=f"{name}: {key}")
            changed = (old["public"] != new["public"]).any(axis=(1, 2))
            for key in ("history_state", "touch", "legal"):
                np.testing.assert_array_equal(old[key][~changed], new[key][~changed], err_msg=f"{name}: {key}")
            for i, question in enumerate(old["row"]):
                rows.append(dict(attempt=int(old["attempt"][i]), question=int(question), action=int(old["code"][i]),
                                 changed_command=int(changed[i]), old_hit=int(old["touch"][i]),
                                 new_hit=int(new["touch"][i]), old_legal=int(old["legal"][i]),
                                 new_legal=int(new["legal"][i])))
    assert len(rows) == len({r["question"] for r in rows}) == 852
    stats = dict(iteration=old_report["iteration"], sha256=old_report["sha256"], seed=old_report["seed"],
                 attempts=len(rows), changed_commands=sum(r["changed_command"] for r in rows))
    for metric, field in (("hit", "contacts"), ("legal", "legal_returns")):
        for variant, report in (("old", old_report), ("new", new_report)):
            total = sum(r[f"{variant}_{metric}"] for r in rows)
            assert total == report["suites"]["continuous"][field]
            stats[f"{variant}_{metric}"] = total
        for label, delta in (("gain", 1), ("loss", -1)):
            stats[f"{metric}_{label}"] = [r["question"] for r in rows if r[f"new_{metric}"] - r[f"old_{metric}"] == delta]
    destination.mkdir(parents=True, exist_ok=True)
    stem = str(old_report["iteration"])
    with (destination / (stem + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (destination / (stem + ".json")).write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("old", "new", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    compare(args.old, args.new, args.output)
