"""Join the two short runs, their original EMA and the archived professor run by Supergate shot."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def vector(row, name):
    return np.array([float(row[name + axis]) for axis in "xyz"])


def angle(u, v, plane=False):
    norm = np.linalg.norm(u) * np.linalg.norm(v)
    if norm < 1e-9:
        return np.nan
    cosine = np.dot(u, v) / norm
    return np.degrees(np.arccos(np.clip(abs(cosine) if plane else cosine, -1, 1)))


def shot_records(folder, offset, protocol):
    receipt = json.loads((folder / "run.json").read_text())
    for key in ("dataset_manifest_sha256", "ready_state_sha256", "model_xml_sha256", "library_sha256",
                "config_sha256", "protocol", "mujoco"):
        assert receipt[key] == protocol[key], (folder, key)
    assert receipt["return_code"] == 0
    label = receipt["policy_groups"][offset // 6]["label"]
    if folder.name == "native" and offset == 0:
        policy = folder.parent / "bundle/exported/policy.onnx"
        with policy.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == receipt["policy_groups"][0]["policy_sha256"]
    result = {}
    for shard in range(6):
        prefix = f"env-{shard + offset}-"
        contacts = {}
        for row in read(folder / (prefix + "kinematics.csv")):
            if row["event"] == "contact":
                contacts.setdefault(int(row["shot"]), row)
        trials = read(folder / (prefix + "results.csv"))
        assert [int(r["shot"]) for r in trials] == list(range(1, 201))
        for i, row in enumerate(trials, 1):
            hit = int(int(row["contacts"]) > 0)
            assert int(row["started"]) and int(row["legal"]) <= hit and hit == (i in contacts)
            result[f"SG3v1-{shard+1:02d}-{i:03d}"] = (hit, int(row["legal"]), contacts.get(i))
    counts = json.loads((folder / "summary.json").read_text())[label]
    assert len(result) == counts["trials"] == 1200
    assert sum(v[1] for v in result.values()) == counts["legal_returns"]
    return result


def analyze(out, mode, focus):
    archive = out.parent
    start = archive / "supergate-professor-planner-58500" / mode
    receipt = json.loads((start / "run.json").read_text())
    records = {k: shot_records(folder, 0, receipt) for k, folder in (
        ("start", start), ("waist", out / "waist" / mode), ("action", out / "action" / mode))}
    if mode == "native":
        records["professor"] = shot_records(archive / "supergate-professor-gap-65205/native", 6, receipt)
    totals = {k: dict(touch=sum(r[0] for r in data.values()), legal=sum(r[1] for r in data.values()),
                      focus98_legal=sum(data[i][1] for i in focus)) for k, data in records.items()}
    paired = {}
    for base in ("start", "waist"):
        paired[base] = {}
        for index, name in enumerate(("touch", "legal")):
            changes = [values[index] - records[base][key][index] for key, values in records["action"].items()]
            paired[base][name] = dict(gained=changes.count(1), lost=changes.count(-1))
    metrics, rows = {}, []
    models = ("start", "waist", "action")
    for key in records["start"]:
        row = dict(id=key, focus98=int(key in focus))
        teacher = records.get("professor", {}).get(key)
        for model, values in records.items():
            hit, legal, c = values[key]
            row.update({model+"_touch": hit, model+"_legal": legal})
            if model == "professor" or mode != "native":
                continue
            scores = {}
            if c is not None:
                v, target = vector(c, "surface_v_"), vector(c, "target_v_")
                scores.update(face_deg=float(c["n_error_deg"]), speed_abs_mps=abs(np.linalg.norm(v)-np.linalg.norm(target)),
                              velocity_3d_mps=np.linalg.norm(v-target), velocity_direction_deg=angle(v, target),
                              center_error_cm=float(c["p_error_m"])*100, clock_abs_ms=abs(float(c["dt_ms"])))
                if teacher[2] is not None:
                    t = teacher[2]
                    scores.update(face_to_prof_deg=angle(vector(c,"racket_n_"),vector(t,"racket_n_"),plane=True),
                                  velocity_to_prof_mps=np.linalg.norm(v-vector(t,"surface_v_")))
            for name in ("face_deg", "speed_abs_mps", "velocity_3d_mps", "velocity_direction_deg",
                         "center_error_cm", "clock_abs_ms", "face_to_prof_deg", "velocity_to_prof_mps"):
                row[model+"_"+name] = scores.get(name)
                metrics.setdefault(name, [])
        rows.append(row)
    for name in metrics:
        sample = [r for r in rows if all(r[m+"_"+name] is not None and np.isfinite(r[m+"_"+name]) for m in models)]
        metrics[name] = dict(n=len(sample), **{m:median(r[m+"_"+name] for r in sample) for m in models})
    write(out / (mode + "-1200.csv"), rows)
    return dict(totals=totals, action_compared_to=paired, paired_medians=metrics)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    out = p.parse_args().out
    focus = {r["id"] for r in read(out.parent / "supergate-professor-planner-58500/paired-1200.csv") if r["focus98"] == "1"}
    assert len(focus) == 98
    report = {mode:analyze(out, mode, focus) for mode in ("native", "stream")}
    models = ("start", "waist", "action")
    probes = {m:read(out / (m+"-probe.csv")) for m in models}
    for model in models:
        assert len(probes[model]) == 192
        for a, b in zip(probes["start"], probes[model]):
            assert all(a[k] == b[k] for k in ("row","family","initial","target"))
    report["teacher_probe_medians"] = {k:{m:median(float(r[k]) for r in probes[m]) for m in models}
                                      for k in ("motor_deg","waist_deg","arm_deg","arm_rate_rad_s")}
    report["individual_joints"] = {k:{m:median(float(r[k]) for r in probes[m]) for m in models}
                                   for k in probes["start"][0] if k.endswith(("_motor_deg","_pose_deg"))}
    labels = dict(face_deg="首触拍面与指令夹角（度）", speed_abs_mps="触点速率绝对误差（m/s）",
                  velocity_3d_mps="触点三维速度误差（m/s）", velocity_direction_deg="触点速度方向误差（度）",
                  center_error_cm="拍心距离目标（cm）", clock_abs_ms="首触时刻绝对误差（ms）",
                  face_to_prof_deg="双方实际拍面平面夹角（度）", velocity_to_prof_mps="与教授实际触点速度之差（m/s）",
                  motor_deg="腰臂十轴电机目标 RMS（度）", waist_deg="腰部三轴姿态 RMS（度）",
                  arm_deg="右臂七轴姿态 RMS（度）", arm_rate_rad_s="右臂七轴角速度 RMS（rad/s）")
    parameters = []
    for source, stats in [("Supergate 教授 Planner", report["native"]["paired_medians"]),
                          ("FT48 击球前60ms", report["teacher_probe_medians"]),
                          ("FT48 击球前60ms", report["individual_joints"])]:
        for name, values in stats.items():
            parameters.append({"样本":source, "误差指标":labels.get(name, name), "共同题数":values.get("n",192),
                               "短训前":values["start"], "只加腰部":values["waist"], "角度加电机目标":values["action"],
                               "实验减对照":values["action"]-values["waist"],
                               "实验减起点":values["action"]-values["start"]})
    write(out / "parameters.csv", parameters)
    (out / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False))
