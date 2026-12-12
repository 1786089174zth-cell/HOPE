"""Report SuperGate zones and FT48 counts. Packet sides do not measure actor switches."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as fp:
        yield from csv.DictReader(fp)


def summary(rows):
    face = [r[2] for r in rows if r[0] and np.isfinite(r[2])]
    return dict(shots=len(rows), hit=sum(r[0] for r in rows), legal=sum(r[1] for r in rows),
                measured_faces=len(face), contact_face_p50_p90_deg=(
                    np.percentile(face, [50, 90]).round(2).tolist() if face else None))


def supergate(directory):
    groups = defaultdict(list)
    files = sorted(directory.glob("env-*-results.csv"))
    if not files:
        raise ValueError("No SuperGate results")
    for file in files:
        prefix = file.name.removesuffix("results.csv")
        contacts, sides = {}, defaultdict(list)
        for k in read(directory / (prefix + "kinematics.csv")):
            if k["event"] == "contact":
                contacts.setdefault(k["shot"], k)
        for packet in read(directory / (prefix + "packets.csv")):
            sides[packet["shot"]].append(int(packet["side"]))
        for row in read(file):
            if not int(row["complete"]):
                continue
            shot = row["shot"]
            contact = contacts.get(shot, {})
            side = sides[shot]
            excess = np.nan
            if contact:
                excess = sum(float(contact["dv_"+a])*float(contact["target_n_"+a]) for a in "xyz")
            entry = (int(int(row["contacts"]) > 0), int(row["legal"]),
                     float(contact.get("n_error_deg", "nan")), len(set(side)) > 1, excess)
            groups["all"].append(entry)
            if not int(row["valid_plans"]):
                continue
            y, z = float(row["strike_y"]) + .7625, float(row["strike_z"]) + .76
            if -.475 <= y < -.075 and z >= 1.15:
                groups["high"].append(entry)
            if -.575 <= y < -.375 and z < 1.15:
                groups["right_low"].append(entry)
            if abs(y) <= .15 and .9 <= z < 1.15:
                groups["waist"].append(entry)
    return {name: dict(summary(rows), mixed_packet_sides=sum(r[3] for r in rows),
                       above_target_normal_speed_030=sum(r[4] > .30 for r in rows))
            for name, rows in groups.items()}


def ft48(path):
    groups = defaultdict(list)
    for row in read(path):
        for key in ("all", "stroke_" + row["action"], "lead_ms_" + row["lead_ms"]):
            groups[key].append((int(row["contact"]), int(row["legal"]),
                                float(row["contact_face_deg"] or "nan")))
    return {key: summary(rows) for key, rows in groups.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--ft48", type=Path)
    args = parser.parse_args()
    result = {"supergate": supergate(args.trace)}
    if args.ft48:
        result["ft48"] = ft48(args.ft48)
    print(json.dumps(result, indent=2, allow_nan=False))
