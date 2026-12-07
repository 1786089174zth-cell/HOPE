"""Relate the recorded first-packet failures and the local stroke-teacher coverage to measured targets."""
import argparse
import csv
import sys
from pathlib import Path
import numpy as np

ap=argparse.ArgumentParser()
ap.add_argument("package",type=Path)
ap.add_argument("evaluation",type=Path)
ap.add_argument("diagnostics",type=Path)
args=ap.parse_args()
sys.path[:0]=[str(args.package),str(args.package/"tools/real")]
from causal_bank import launches, camera_tracks
from supermimic_hope.core import mixed_six as m

def write(name,records):
    with (args.diagnostics/name).open("w",newline="") as f:
        w=csv.DictWriter(f,list(records[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(records)

data,adapter,raw,teacher,n_prof,offset=m.load_bank("train",revised=True)
with m.flight_archive("heldout") as a:
    archive_rows=a["rows"]
    n_snap=np.diff(a["offsets"])
    is_edge=a["edge_generated"]
    truth=a["truth"]
index={int(row+offset):i for i,row in enumerate(archive_rows)}
row_id,_,_,p,v,w,*_=launches(192,37,"heldout")
np.testing.assert_array_equal(archive_rows[~is_edge],row_id)
tracks,rebuilt,_=camera_tracks(p,v,w,1.0,38)
np.testing.assert_allclose(truth[~is_edge],rebuilt,atol=1e-9)
max_x=np.array([tr[:int(np.ceil(end[0]*300))+1,0].max() if np.isfinite(end[0]) else np.nan for tr,end in zip(tracks,rebuilt)])
with (args.evaluation/"heldout_45000.csv").open() as f:
    scores=[r for r in csv.DictReader(f) if r["mode"]=="delayed"]
forecast=[]
for r in scores:
    row=int(r["row"])
    i=index[row]
    visible=bool(r["first_lead_s"])
    observed=float(max_x[i]) if not is_edge[i] else None
    forecast.append(dict(row=row, flight_origin="added_edge" if is_edge[i] else "original_replay",
                         snapshot_count=n_snap[i], visible=int(visible), max_observed_x_m=observed,
                         net_x_m=1.37, required_opponent_x_m=1.42, mesh_contact=r["mesh_contact"],
                         legal_return=r["legal_return"]))
    if not visible:
        assert n_snap[i]==0 and observed is not None and observed < 1.42
assert sum(not r["visible"] for r in forecast)==59
write("forecast_evidence_192.csv", forecast)

with (args.diagnostics/"impact_three.csv").open() as f:
    hits=list(csv.DictReader(f))
cases={}
for hit in hits:
    if hit["model"] not in ("six_050","six_058") or hit["style_code"] not in ("1","2"):
        continue
    # Fixed-HOME Y is expressed relative to the surveyed nominal centre in this scene.
    y=float(hit["target_y"])+.7625
    key=(hit["model"],int(hit["style_code"]),round(y/.005)*.005)
    cases.setdefault(key,[]).append([y,float(hit["target_z"]),*[float(hit["desired_"+a]) for a in "xyz"]])
prof=np.arange(len(teacher))<n_prof
bins=[]
for (model,code,ybin),group in sorted(cases.items()):
    y,z,*v=np.median(group,axis=0)
    close=((adapter["family"]==code-1)&(abs(data["target_position_offset"][:,1]-y)<=.05)
           &(abs(data["target_position_offset"][:,2]-z)<=.05)
           &(np.linalg.norm(data["target_velocity"]-v,axis=1)<=.4))
    bins.append(dict(model=model,style=code,repeat_count=len(group),relative_y_m=y,target_z_m=z,
                     desired_vx=v[0],desired_vy=v[1],desired_vz=v[2],window_y_m=.05,window_z_m=.05,
                     velocity_distance_mps=.4,ft48_neighbors=sum(close&prof),
                     ft48_verified=sum(close&prof&teacher),native_neighbors=sum(close&~prof),
                     native_verified=sum(close&~prof&teacher)))
write("teacher_neighborhoods.csv",bins)
