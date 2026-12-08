"""Grade six stroke clips on each train-side physically matched flight with a timely command."""
import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

import verify_six_bank as audit
from expand_six_flights import save_shard, sha
from supermimic_hope.core import mixed_six as six
from supermimic_hope.core.verified_strokes import teacher_file


class FlightAudit(audit.Audit):
    def __init__(self, args):
        self.args = args
        self.boundary = json.loads((six.ASSETS / "contract_v2.json").read_text())["boundary_width_m"]
        bank, _, rows, _, _, self.offset = six.load_bank("train", revised=True, early_prepare=True)
        self.baseline = rows
        feature = audit.features(bank["target_position_offset"], bank["target_velocity"])
        with np.load(teacher_file("train")) as t:
            raw, family = t["raw"], t["family"]
            ix = np.searchsorted(rows, raw)
            np.testing.assert_array_equal(rows[ix], raw)
            params = np.column_stack((t["waist"], t["delta_q"], t["delta_dq"]))
        self.seeds = []
        for f in range(6):
            valid = family == f
            self.seeds.append((params[valid], cKDTree(feature[ix[valid]]), raw[valid]))
        if args.native_dir:
            sys.path.insert(0, str(args.native_dir.resolve()))
            native = importlib.import_module("six_ik_native")
        else:
            build = args.output / "build"
            build.mkdir(exist_ok=True)
            native = audit.compile_native(build)
        self.engine_sha = sha(native.__file__)
        self.clock = audit.Clocks(args.config, native, args.threads)

    def from_flight(self, flight):
        mask = flight["match"]
        raw = self.offset + flight["rows"][mask]
        truth, incoming, cmd = (flight[k][mask] for k in ("truth", "incoming", "target_velocity"))
        self.pos = np.column_stack((np.full(len(raw), .58), truth[:, 2] + .4225, truth[:, 3] + .76)).astype("f4")
        self.data = dict(row=raw, family=six.styles(self.pos[:, 1]), cmd=cmd.astype("f4"),
                         question=np.column_stack((self.pos, incoming, truth[:, 0] - np.rint(truth[:, 0] / .02) * .02)),
                         notice=truth[:, 0].astype("f4"), source_family=np.full(len(raw), -1, np.int8),
                         split=np.zeros(len(raw), np.int8), stream=np.ones(len(raw), bool))
        features = audit.features(self.pos, self.data["cmd"])
        self.pools, self.exact = [], []
        for params, tree, seed_rows in self.seeds:
            _, near = tree.query(features, k=2, workers=1)
            self.pools.append((params, near))
            # Only overlapping original train flights have exact row-matched seeds.
            overlap = np.flatnonzero(np.isin(raw, self.baseline))
            known = {int(i): np.flatnonzero(seed_rows == raw[i]) for i in overlap}
            self.exact.append({i: ids for i, ids in known.items() if len(ids)})
        return self.shard(np.arange(len(raw)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flights", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--grade-batch", type=int, default=384)
    parser.add_argument("--native-dir", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.set_num_threads(1)
        job = FlightAudit(args)
        manifest = json.loads((args.flights / "manifest.json").read_text())
        context = dict(replay=sha(args.flights / "manifest.json"), verifier=sha(audit.__file__),
                       engine=job.engine_sha, adapter=sha(__file__), config=sha(args.config), seeds=sha(teacher_file("train")),
                       motion=six.sha(six.ASSETS / "manifest.json"), robot=sha(audit.a3.GATE3_XML),
                       physics_scorer=sha(audit.PKG / "tools/supergate/check_window_landing.py"),
                       task=sha(audit.PKG / "supermimic_hope/core/task.py"), stages=audit.STAGES)
        stamp = args.output / "manifest.json"
        if stamp.exists() and context != json.loads(stamp.read_text()):
            raise ValueError("IK context changed. Use a different directory.")
        stamp.write_text(json.dumps(context, indent=2))
        for number in range((manifest["candidates"] + manifest["chunk"] - 1) // manifest["chunk"]):
            path = args.flights / f"flight-{number:05d}.npz"
            while not path.is_file():
                time.sleep(3)
            dest = args.output / f"ik-{number:05d}.npz"
            if dest.exists():
                with np.load(dest) as z:
                    if str(z["flight_sha"]) != sha(path):
                        raise ValueError(f"Replay shard changed: {path}")
                continue
            tick = time.perf_counter()
            with np.load(path) as z:
                result = job.from_flight(z)
            passed = result["stage"] == audit.PASS
            if number == 0:
                checks = job.compare_to_project(result)
                if not checks or not all(x["project_legal"] and x["landing_difference_m"] < .003 for x in checks):
                    raise ValueError(f"Independent mesh replay mismatch: {checks}")
                (args.output / "independent_checks.json").write_text(json.dumps(checks, indent=2))
            save_shard(dest, **result, flight_sha=np.array(sha(path)))
            print(number, "graded", len(passed), "with teacher", int(passed.any(1).sum()), "per stroke",
                  passed.sum(0).tolist(), "seconds", round(time.perf_counter() - tick, 2), flush=True)


if __name__ == "__main__":
    main()
