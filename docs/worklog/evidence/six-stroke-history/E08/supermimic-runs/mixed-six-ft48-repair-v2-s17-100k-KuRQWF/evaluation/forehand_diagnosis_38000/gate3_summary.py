"""Collect Gate3's raw, forward-going and legal outcomes from each paired scene."""
import argparse
import csv
import json
from pathlib import Path

ap=argparse.ArgumentParser()
ap.add_argument("diagnostics",type=Path)
ap.add_argument("legacy",type=Path)
a=ap.parse_args()
d=a.diagnostics
runs=[("Four-stroke 35866",.50,a.legacy),
      ("Six-stroke 38000",.50,d.parent/"gate3_38000_fixed_home100"/"rally"),
      ("Six-stroke 38000",.58,d/"six_station058"),("Professor FT48 137000",.58,d/"ft48_station058_control"),
      ("Six-stroke 45000",.50,d/"six_45000_station050"),("Six-stroke 45000",.58,d/"six_45000_station058")]
out=[]
for model,station,path in runs:
    p=json.loads((path/"pp_physical_ball_report.json").read_text())
    r=json.loads((path/"pp_rally_report.json").read_text())
    assert p["trajectory_complete_count"]==r["engaged_serves"]==r["serves"]==100
    groups=r["physical_evidence_by_planner_side"]["by_side"]
    all_ids={x['shot_id'] for x in p['rows']}
    assert set(groups["forehand"]["shot_ids"])|set(groups["backhand"]["shot_ids"])==all_ids
    for side in ("all","forehand","backhand"):
        ids=all_ids if side=="all" else set(groups[side]["shot_ids"])
        rows=[x for x in p['rows'] if x["shot_id"] in ids]
        counts=dict(shots=len(rows),raw_racket_touch=sum(bool(x["racket_events"]) for x in rows),
                    forward_contact=sum(x["contact_pass"] for x in rows),legal_return=sum(x["landing_pass"] for x in rows))
        if side!="all":
            assert counts["forward_contact"]==groups[side]["contacts"]
            assert counts["legal_return"]==groups[side]["legal_landings"]
        out.append(dict(model=model,station_distance_m=station,side=side,**counts,
                        run_falls=r["falls"],report=str(path/"pp_physical_ball_report.json")))
with (d/"gate3_by_hand.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,list(out[0]),lineterminator="\n")
    w.writeheader(); w.writerows(out)
