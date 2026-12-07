"""Build the six-stroke sampler index from a completed per-question offline IK audit."""

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from supermimic_hope.core import mixed_six


def build(results, output):
    table = results / "per_question.csv.gz"
    manifest_path = results.parent / "manifest.json"
    receipt = json.loads((results / "receipt.json").read_text())
    manifest = json.loads(manifest_path.read_text())
    table_sha = mixed_six.sha(table)
    if (table_sha != receipt["output_sha256"][table.name]
            or mixed_six.sha(manifest_path) != receipt["source_contract_sha256"]
            or manifest["source_ft48_sha256"] != mixed_six.FT48_SHA
            or manifest["six_manifest_sha256"] != mixed_six.sha(mixed_six.ASSETS / "manifest.json")
            or manifest["asset_contract_sha256"] != mixed_six.sha(mixed_six.ASSETS / "contract_v3.json")
            or tuple(manifest["stroke_order"]) != mixed_six.NAMES):
        raise ValueError("Audit receipt, source bank or six-stroke contract differs")

    rows = {"train": [], "heldout": []}
    stages = set(manifest["stage_names"]) - {"unattempted"}
    with gzip.open(table, "rt", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] == "professor_unqualified":
                continue
            statuses = [row[f"status_{i}"] for i in range(len(mixed_six.NAMES))]
            count = statuses.count("verified")
            if not stages.issuperset(statuses) or count != int(row["verified_count"]):
                raise ValueError(f"Incomplete IK audit for row {row['raw_row']}")
            rows[row["split"]].append((int(row["raw_row"]), count > 0))

    index = dict(audit_table_sha256=table_sha, contract_sha256=manifest["asset_contract_sha256"],
                 motion_sha256=manifest["six_manifest_sha256"])
    for split, pairs in rows.items():
        _, _, raw, _, fixed_count, _ = mixed_six.load_bank(split)
        ids, valid = zip(*sorted(pairs))
        if not np.array_equal(raw, ids):
            raise ValueError(f"Missing, duplicate or unexpected {split} row IDs in the audit")
        valid = np.asarray(valid, dtype=bool)
        index[split], index[split + "_rows_sha256"] = valid, mixed_six.row_digest(raw)
        for source, part in (("ft48", valid[:fixed_count]), ("continuous", valid[fixed_count:])):
            totals = receipt["split_counts"][f"{source}_{split}"]
            if (len(part), int(part.sum())) != (totals["rows"], totals["any_verified"]):
                raise ValueError(f"IK eligibility differs from the receipt for {source}/{split}")
            print(f"{split} {source}: {part.sum()} verified of {len(part)}")

    # Replace only after both splits have been checked and serialized.
    with NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as tmp:
        path = Path(tmp.name)
    try:
        np.savez_compressed(path, **index)
        path.chmod(0o644)
        path.replace(output)
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="directory containing per_question.csv.gz and receipt.json")
    parser.add_argument("--out", type=Path, default=mixed_six.ASSETS / "ik_eligibility.npz")
    args = parser.parse_args()
    build(args.results, args.out)
