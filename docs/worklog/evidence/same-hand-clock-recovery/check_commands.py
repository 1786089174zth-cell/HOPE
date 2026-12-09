"""Compare all public commands to the pinned two-packet baseline, optionally score an EMA replay."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys
import types

import numpy as np

from supermimic_hope.core import causal_stream

HERE = Path(__file__).resolve().parent
EVIDENCE_B = HERE.parent / "locked-opposite-two-packets"
sys.path.insert(0, str(EVIDENCE_B))
from analyze import read_flights
from native_parity import compare

BASE = "82f58d28cc1345bff3fbbc1370f8536dba4f1c48"
REPO = HERE.parents[3]
CORE = Path(causal_stream.__file__).resolve().relative_to(REPO).as_posix()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--ema-csv", type=Path, help="by_question.csv from run_ema.py on this checkout")
    args = parser.parse_args()
    if bool(args.probe) != bool(args.bundle):
        parser.error("--probe and --bundle must be supplied together")
    old = types.ModuleType("pinned_causal_stream")
    old.__package__ = causal_stream.__package__
    source = subprocess.check_output(["git", "-C", str(REPO), "show", f"{BASE}:{CORE}"])
    exec(compile(source, f"{BASE}:{CORE}", "exec"), old.__dict__)
    os.environ["HOPE_EXPERIMENT_TWO_PACKET"] = "1"
    cfg, flights = read_flights()
    with (EVIDENCE_B / "results/by_attempt.csv").open() as f:
        records = list(csv.DictReader(f))
    assert len(records) == len({r["question"] for r in records}) == 852
    changed = set()
    ticks = 0
    for r in records:
        q, pose = int(r["question"]), int(r["starting_pose"])
        events, routes, truth = flights[q]
        n = round(truth[0] / .02) + 1
        valid = events[:, 13] == 1
        options = dict(ticks=n, pose=pose, early_prepare=True, routes=routes[valid],
                       **causal_stream.replay_revision_info(events, cfg))
        b = old.timeline(events[valid], cfg, **options)
        c = causal_stream.timeline(events[valid], cfg, **options)
        start = max(0, n-61)  # the actor sees up to 60 ticks before the strike anchor
        delta = np.flatnonzero((b[start:] != c[start:]).any(axis=1)) + start
        np.testing.assert_array_equal(b[:, 8:11], c[:, 8:11])
        if len(delta):
            changed.add(q)
            k = delta[0]
            assert int(r["B_hit"]) == int(r["B_legal"]) == 0
            np.testing.assert_array_equal(np.delete(b[k], 6), np.delete(c[k], 6))
            print(f"{q}: first change {20*k} ms; final time error "
                  f"{1000*(b[-1,6]-truth[0]):+.2f} -> {1000*(c[-1,6]-truth[0]):+.2f} ms")
        if args.probe:
            diffs = compare(q, pose, events, routes, n, args.probe, args.bundle, cfg)
            assert not diffs, (q, diffs[:1])
        ticks += n
    assert changed == {665477, 603233, 806444}, changed
    print(f"Public commands: {len(records)} questions; {len(changed)} changed; {ticks} ticks")
    if args.probe:
        print("Native parity: all ticks matched")
    if args.ema_csv:
        with args.ema_csv.open() as f:
            ema = list(csv.DictReader(f))
        assert len(ema) == 852
        for result, base in zip(ema, records):
            q = int(result["row"])
            assert q == int(base["question"]) and int(result["code"]) == int(base["action"])
            outcome = int(result["contact"]), int(result["legal"])
            if q in changed:
                print(f"{q}: contact={outcome[0]}, legal={outcome[1]}")
            else:
                assert outcome == (int(base["B_hit"]), int(base["B_legal"])), q
        print("Physical contacts / legal:",
              sum(int(r["contact"]) for r in ema), sum(int(r["legal"]) for r in ema))


if __name__ == "__main__":
    main()
