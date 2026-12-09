"""Matched outcomes and face error on identical shots; missing angle samples stay missing."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

here = Path(sys.argv[1]).resolve()
parent = here.parent / "supergate-professor-planner-25000"
arms = {"start": parent, "A": here / "pilot-A", "B": here / "pilot-B"}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def closest(curve, column, goal):
    pos = min(curve, key=lambda r: abs(r[column] - goal), default=None)
    if pos is not None and abs(pos[column] - goal) <= 10.01:
        return pos[2]
    return None


def load_native(directory):
    result = {}
    for shard in range(6):
        def table(name):
            return read(directory / "native" / f"env-{shard}-{name}.csv")
        contacts = {int(r["shot"]): r for r in table("kinematics") if r["event"] == "contact"}
        curves = defaultdict(list)
        for r in table("curve"):
            curves[int(r["shot"])].append(tuple(float(r[k]) for k in ("sim_ms", "to_target_ms", "face_deg")))
        for r in table("results"):
            shot = int(r["shot"])
            contact = contacts.get(shot)
            assert (int(r["contacts"]) > 0) == bool(contact)
            key = f"SG3v1-{shard+1:02d}-{shot:03d}"
            assert key not in result
            result[key] = dict(touch=int(bool(contact)), legal=int(r["legal"]),
                               planned_minus60=closest(curves[shot], 1, -60),
                               contact_minus60=closest(curves[shot], 0, float(contact["t"])*1000-60) if contact else None,
                               first_contact=float(contact["n_error_deg"]) if contact else None)
    assert len(result) == 1200
    return result


def compare(banks):
    keys = list(banks["start"])
    assert all(list(v) == keys for v in banks.values())
    rows = [dict(id=k, **{a+"_"+metric: v[k][metric] for a, v in banks.items() for metric in v[k]}) for k in keys]
    counts = {a: {m: sum(r[a+"_"+m] for r in rows) for m in ("touch", "legal")} for a in arms}
    flips = {m: dict(gained=sum(r["B_"+m] > r["A_"+m] for r in rows),
                     lost=sum(r["B_"+m] < r["A_"+m] for r in rows)) for m in ("touch", "legal")}
    return rows, dict(counts=counts, B_vs_A=flips)


native, sg = compare({a: load_native(d) for a,d in arms.items()})
prior = {r["id"]: int(r["old98"]) for r in read(parent/"paired-1200.csv")}
for r in native:
    r["original_focus"] = prior[r["id"]]
assert sum(r["original_focus"] for r in native) == 98
for name, subset in (("all",native), ("focus98",[r for r in native if r["original_focus"]])):
    sg[name] = {}
    for metric in ("planned_minus60", "contact_minus60", "first_contact"):
        common = [r for r in subset if all(r[a+"_"+metric] is not None for a in arms)]
        sg[name][metric] = dict(n=len(common), **{a: round(median(r[a+"_"+metric] for r in common),2) for a in arms})
    sg[name]["legal"] = {a:sum(r[a+"_legal"] for r in subset) for a in arms}
save(here/"supergate-paired.csv", native)
cont = {}
for a, d in arms.items():
    path = (here/"continuous-baseline" if a=="start" else d/"continuous") / "by_question.csv"
    cont[a] = {r["row"]:dict(touch=int(r["contact"]),legal=int(r["legal"])) for r in read(path)}
    assert len(cont[a]) == 852
continuous, stream = compare(cont)
save(here/"continuous-paired.csv", continuous)
(here/"comparison.json").write_text(json.dumps(dict(supergate=sg,continuous=stream), indent=2))
