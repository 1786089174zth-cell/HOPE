"""Reproduce calibration from training flights and motor trials; evaluate lock decisions by held-out flight."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from supermimic_hope.core.causal_stream import DATA, timeline


def calibration(cfg):
    with np.load(DATA / "train/packets.npz") as bank:
        offsets, packets, truth = bank["offsets"], bank["packets"], bank["truth"]
        bins = [[] for _ in cfg["radius_m"]]
        for i in np.flatnonzero(bank["match"]):
            seq = packets[offsets[i] : offsets[i + 1]]
            lead = seq[:, 4] - np.ceil((seq[:, 0] + cfg["transport_s"] + cfg["solve_s"]) / 0.02 - 1e-8) * 0.02
            index = np.searchsorted(cfg["lead_upper_s"], lead)
            for j, group in enumerate(bins):
                y = seq[(seq[:, 13] == 1) & (lead > cfg["freeze_s"]) & (index == j), 6]
                if len(y):
                    group.append(np.max(abs(y - truth[i, 2])))
    radii = [np.ceil(np.quantile(g, 0.9) * 1000) / 1000 for g in bins]
    return radii, motor_deadlines(DATA / "motor_switch.csv", 4), motor_deadlines(DATA / "motor_boundary.csv", 2)


def motor_deadlines(path, families):
    with path.open() as f:
        records = list(csv.DictReader(f))
    deadlines = []
    for family in range(families):
        rows = [r for r in records if int(r["family"]) == family]
        rates = {}
        for horizon in sorted({float(r["notice_s"]) for r in rows}):
            selected = [r for r in rows if float(r["notice_s"]) == horizon]
            rates[horizon] = sum(int(r["composite"]) for r in selected) / sum(
                int(r["attempts"]) for r in selected
            )
        deadlines.append(min(h for h, r in rates.items() if r >= 0.8 * max(rates.values())))
    return deadlines


def compare(cfg):
    output = []
    for label, archive, immediate, first in (
        ("late", "heldout_late", True, False),
        ("immediate", "heldout", True, False),
        ("delayed", "heldout", False, False),
        ("first_only", "heldout", False, True),
    ):
        with np.load(DATA / archive / "packets.npz") as bank:
            offsets, packets, truth = bank["offsets"], bank["packets"], bank["truth"]
            valid = np.flatnonzero(bank["match"])
        received = first_wrong = corrected = locked_wrong = locked = 0
        for i in valid:
            seq = packets[offsets[i] : offsets[i + 1]]
            public = timeline(
                seq[seq[:, 13] == 1], cfg, first, immediate, ticks=int(np.floor(truth[i, 0] / 0.02)) + 1
            )
            available = public[public[:, 9] > 0]
            if not len(available):
                continue
            received += 1
            true_side = 1 if truth[i, 2] - cfg["home_y"] <= cfg["split_y"] else -1
            wrong = (1 if available[0, 1] <= cfg["split_y"] else -1) != true_side
            first_wrong += int(wrong)
            last = public[-1, 8]
            locked += int(last != 0)
            corrected += int(wrong and last == true_side)
            locked_wrong += int(last == -true_side)
        output.append(
            dict(
                mode=label,
                flights=len(valid),
                received=received,
                first_wrong=first_wrong,
                corrected=corrected,
                locked=locked,
                locked_wrong=locked_wrong,
            )
        )
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", action="store_true")
    args = p.parse_args()
    path = DATA / "contract.json"
    cfg = json.loads(path.read_text())
    radii, deadlines, boundary = calibration(cfg)
    if args.fit:
        cfg.update(radius_m=radii, lock_lead_s=deadlines, boundary_width_m=0.08, boundary_lock_lead_s=boundary)
        path.write_text(json.dumps(cfg, indent=2) + "\n")
    elif radii != cfg["radius_m"] or deadlines != cfg["lock_lead_s"] or boundary != cfg["boundary_lock_lead_s"]:
        raise ValueError(f"Recalibration required: {radii}, {deadlines}")
    rows = compare(cfg)
    with (DATA / "lock_comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(rows)
