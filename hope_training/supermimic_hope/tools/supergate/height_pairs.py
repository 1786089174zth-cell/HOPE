"""Read-only height audit. Fix IDs by the reference Native plan before comparing runs.

Example: python height_pairs.py --reference old/native --candidate raw=raw/native:0
         --candidate masked=masked/native:0 --output new_dir
The zero-based group follows the final colon. Six launch sequences form one group.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def read(folder, group=0):
    receipt = json.loads((folder / "run.json").read_text())
    if receipt["return_code"] or not 0 <= group < len(receipt["policy_groups"]):
        raise ValueError(f"Incomplete run or missing policy group in {folder}")
    count = receipt["cases_per_environment"]
    out = {}
    for shard in range(6):
        env = 6 * group + shard
        first = {}
        for r in rows(folder / f"env-{env}-kinematics.csv"):
            if r["event"] == "contact":
                first.setdefault(int(r["shot"]), r)
        for r in rows(folder / f"env-{env}-results.csv"):
            j = int(r["shot"])
            key = f"{shard+1:02d}-{j:03d}"
            if key in out or not 1 <= j <= count or int(r["started"]) != 1:
                raise ValueError(f"Duplicated, missing or unstarted trial {key}")
            hit, legal = int(r["contacts"]) > 0, int(r["legal"])
            if (legal and not hit) or hit != (j in first):
                raise ValueError(f"Contact and outcome disagree for {key}")
            peak = float(r["max_torque_ratio"])
            if not math.isfinite(peak):
                raise ValueError(f"Invalid torque demand for {key}")
            d = dict(qid=key, valid_plans=int(r["valid_plans"]), complete=int(r["complete"]),
                     hit=int(hit), legal=legal, peak_request=peak, over=int(peak > 1),
                     height=float(r["strike_z"]) + .76 if int(r["valid_plans"]) else None,
                     pitch=None, angle=None, speed_error=None)
            if hit:
                k = first[j]
                def elevation(name):
                    return math.degrees(math.asin(float(k[name + "_n_z"])))
                d.update(pitch=elevation("racket")-elevation("target"), angle=float(k["n_error_deg"]),
                         speed_error=math.sqrt(sum((float(k["surface_v_"+a])-float(k["target_v_"+a]))**2
                                                   for a in "xyz")))
            out[key] = d
    if len(out) != 6 * count:
        raise ValueError(f"Missing launches in {folder}")
    return receipt, out


def summarize(ids, ref, data):
    r = [data[q] for q in ids]
    def total(k):
        return sum(x[k] for x in r)
    shared = [x for x in r if x["hit"] and ref[x["qid"]]["hit"]]
    def common(k):
        return median(x[k] for x in shared) if shared else None
    return dict(n=len(ids), commanded=sum(x["valid_plans"] > 0 for x in r), hit=total("hit"),
                legal=total("legal"), unfinished=len(r)-total("complete"), over=total("over"),
                gained=sum(data[q]["legal"] > ref[q]["legal"] for q in ids),
                lost=sum(data[q]["legal"] < ref[q]["legal"] for q in ids),
                shared_contacts=len(shared), pitch_deg_median=common("pitch"),
                angle_deg_median=common("angle"), speed_error_mps_median=common("speed_error"))


def write(path, data):
    with path.open("x", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=data[0])
        w.writeheader()
        w.writerows(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--candidate", action="append", default=[])
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    info, ref = read(args.reference)
    ids = [q for q, r in ref.items() if r["height"] is not None and 1.25 <= r["height"] < 1.40]
    if not ids:
        p.error("No reference commands at 125–140 cm")
    summary, trials, provenance = [], [], {}
    for spec in ["reference="+str(args.reference)+":0", *args.candidate]:
        label, value = spec.split("=", 1)
        folder, index = value.rsplit(":", 1)
        if label in provenance:
            p.error("Duplicate run label")
        other, data = read(Path(folder), int(index))
        for k in ("dataset_manifest_sha256", "cases_per_environment", "model_xml_sha256",
                  "ready_state_sha256", "mujoco", "protocol"):
            if info[k] != other[k]:
                p.error(f"Unpaired {k} in {label}")
        provenance[label] = {"policy": other["policy_groups"][int(index)], "run": str(Path(folder).resolve()),
                             "library": other["library_sha256"], "dataset": other["dataset_manifest_sha256"],
                             "config": other["config_sha256"]}
        for band, subset in (("all", list(ref)), ("reference_125_140", ids)):
            summary.append(dict(run=label, band=band, **summarize(subset, ref, data)))
        trials.extend(dict(run=label, ref_z=ref[q]["height"], **data[q]) for q in ids)
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output/"summary.csv", summary)
    write(args.output/"paired.csv", trials)
    (args.output/"sources.json").write_text(json.dumps(provenance, indent=2)+"\n")


if __name__ == "__main__":
    main()
