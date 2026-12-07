"""Compare matched Gate3 flights after changing only how early the runner locks a stroke."""
import argparse
import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

def flight_rows(path):
    def receipt(name):
        return json.loads((path/(name+".json")).read_text())
    summary=receipt("pp_rally_report")
    physics=receipt("pp_physical_ball_report")
    assert summary["serves"]==summary["engaged_serves"]==physics["trajectory_complete_count"]==100
    with (path/"pp_ball_trajectories.csv").open() as f:
        launched={}
        for row in csv.DictReader(f):
            if row["active"] in ("1","1.0"):
                launched.setdefault(int(row["shot_id"]),[float(row[k]) for k in ("x","y","z")])
    with (path/"pp_planner_debug.csv").open() as f:
        commands={}
        for row in csv.DictReader(f):
            if int(row["wire_valid"]):
                flight=int(row["flight_id"])
                shot=int(row["one_shot_flight_seq"])
                assert commands.setdefault(flight,shot)==shot
    rx=re.compile(r"\[pp stroke lock\] tick=(\d+) flight=(\d+) side=(-?\d+) stroke=(\d+) tts=([\d.\-]+)")
    locks={}
    for m in rx.finditer((path/"pp_runner.log").read_text()):
        tick,flight,side,style=map(int,m.group(1,2,3,4))
        shot=commands[flight]
        assert shot not in locks
        locks[shot]=(side,style,float(m[5]),tick)
    assert len(locks)==len(launched)==100
    with (path/"pp_runner_trace.csv").open() as f:
        tick_ns={int(r["tick"]):int(r["wall_time_ns"]) for r in csv.DictReader(f)}
    result={}
    for r in physics["rows"]:
        i=r["shot_id"]
        result[i]={"initial_y":launched[i][1],"raw_touch":int(bool(r["racket_events"])),
                   "forward":int(r["contact_pass"]),"legal":int(r["landing_pass"]),
                   "side":locks[i][0],"stroke":locks[i][1],"lock_lead_s":locks[i][2],
                   "lock_to_contact_s":((r["racket_events"][0]["stamp_ns"]-tick_ns[locks[i][3]])/1e9
                                        if r["racket_events"] else None)}
    return result,receipt("run")

ap=argparse.ArgumentParser()
ap.add_argument("diagnostics",type=Path)
ap.add_argument("--baseline",default="six_45000_station058")
ap.add_argument("--early",default="six_45000_station058_immediate")
ap.add_argument("--output",default="lock_timing_control_45000.csv")
args=ap.parse_args()
root=args.diagnostics
a,ar=flight_rows(root/args.baseline)
b,br=flight_rows(root/args.early)
for k in ("scene_sha256","policy_sha256","deploy_sha256","runner_sha256"):
    assert ar[k]==br[k],k
assert a.keys()==b.keys()
result=[]
for i in sorted(a):
    assert abs(a[i]["initial_y"]-b[i]["initial_y"])<1e-5
    pair={"shot_id":i,"launch_y_relative_m":round(a[i]["initial_y"]+.7625,3)}
    for mode, rows in (("delayed",a),("immediate",b)):
        pair.update({mode+"_"+key:v for key,v in rows[i].items() if key!="initial_y"})
    result.append(pair)
with (root/args.output).open("w",newline="") as f:
    w=csv.DictWriter(f,list(result[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(result)
for k in [None,*sorted({r["launch_y_relative_m"] for r in result})]:
    group=[r for r in result if k is None or r["launch_y_relative_m"]==k]
    line=[k,len(group)]
    for mode in ("delayed","immediate"):
        line+= [sum(r[mode+"_"+s] for r in group) for s in ("raw_touch","forward","legal")]
        line+=[round(statistics.median(r[mode+"_lock_lead_s"] for r in group),3)]
    line += [sum(r["delayed_side"] != r["immediate_side"] for r in group),
             sum(r["delayed_stroke"] != r["immediate_stroke"] for r in group)]
    print(*line)
