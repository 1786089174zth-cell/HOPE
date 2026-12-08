"""Require matched physical trials, nominal outcomes and agreement with the diagnostic EMA replay."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("A", "B", "diagnostic", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    records = []
    totals = {}
    for run in (args.A, args.B):
        result = json.loads((run / "summary.json").read_text())
        assert (
            result["iteration"] == 65205 and result["actor"] == "actor_ema" and result["seed"] == 17
        )
        assert (
            result["sha256"] == "164d6aebdea6603273d7c18db48a7d3049744163865b3c8c729200e3963d3281"
        )
    for a in sorted(args.A.glob("continuous-*.npz")):
        with (
            np.load(a) as x,
            np.load(args.B / a.name) as y,
            np.load(args.diagnostic / "original" / a.name) as d0,
            np.load(args.diagnostic / "first5" / a.name) as d1,
        ):
            for key in ("initial", "attempt", "row", "center", "vin", "spin", "lead", "offset"):
                np.testing.assert_array_equal(x[key], y[key])
            for prod, diag in [(x, d0), (y, d1)]:
                for key in ("initial", "row", "attempt", "code", "state", "touch", "legal"):
                    np.testing.assert_array_equal(prod[key], diag[key])
                np.testing.assert_allclose(prod["public"], diag["public"], atol=1e-6, rtol=0)
            for j, (attempt, q) in enumerate(zip(x["attempt"], x["row"])):
                r = dict(attempt=int(attempt), question=int(q))
                for name, z in [("A", x), ("B", y)]:
                    pts = z["public"][j]
                    t = np.flatnonzero(pts[:, 9])
                    # For long tracks use the native launch clock from the archive in the receiver evidence.
                    r[name + "_first_lead_ms"] = (
                        round((z["offset"][j] + (60 - t[0]) * 0.02) * 1000, 3) if len(t) else ""
                    )
                    r[name + "_action"] = int(z["code"][j])
                    r[name + "_contact"] = int(z["touch"][j])
                    r[name + "_legal"] = int(z["legal"][j])
                records.append(r)
    assert [r["attempt"] for r in records] == list(range(1, 853)) and len(
        {r["question"] for r in records}
    ) == 852
    for field in ("contact", "legal"):
        cols = np.array([[r[s + "_" + field] for s in ("A", "B")] for r in records])
        a, b = cols.T
        totals[field] = dict(
            A=int(a.sum()),
            B=int(b.sum()),
            gained=[r["question"] for r, k in zip(records, b > a) if k],
            lost=[r["question"] for r, k in zip(records, b < a) if k],
        )
    assert totals["contact"] == dict(
        A=814, B=819, gained=[691961, 1044061, 1044098, 1044139, 986941], lost=[]
    )
    assert totals["legal"] == dict(A=736, B=738, gained=[691961, 986941], lost=[])
    with (args.out / "heldout_by_question.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        w.writeheader()
        w.writerows(records)
    (args.out / "paired_results.json").write_text(
        json.dumps(
            dict(
                seed=17,
                checkpoint_sha256=result["sha256"],
                iteration=65205,
                attempts=len(records),
                diagnostic_state_mismatches=0,
                **totals,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
