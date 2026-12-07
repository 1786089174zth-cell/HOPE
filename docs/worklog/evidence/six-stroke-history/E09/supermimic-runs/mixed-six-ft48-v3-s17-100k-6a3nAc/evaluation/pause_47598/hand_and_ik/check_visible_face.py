"""Identify which physical face was presented at the recorded first mesh contact."""
import argparse,csv,importlib.util,sys
from pathlib import Path
import numpy as np
import mujoco
p=argparse.ArgumentParser()
for key in ("pkg","nohope","out"):p.add_argument(key,type=Path)
arg=p.parse_args()
sys.path.insert(0,str(arg.pkg))
import train
from scipy.interpolate import CubicSpline
from supermimic_hope import a3
file=arg.nohope/"hope_training/supermimic_hope/supermimic_hope/core/return_event.py"
spec=importlib.util.spec_from_file_location("geometry",file);geometry=importlib.util.module_from_spec(spec);spec.loader.exec_module(geometry)
m=mujoco.MjModel.from_xml_path(str(a3.GATE3_XML));d=mujoco.MjData(m);site=m.site(a3.RACKET_SITE).id
joints=m.jnt_qposadr[[m.joint(k).id for k in a3.JOINTS]]
normals,edges,faces=geometry.blade_geometry(m,site)
records=[]
for archive in sorted(list(arg.out.glob("motion_*.npz"))+list(arg.out.glob("ik_motion_*.npz"))):
    with np.load(archive) as z:
        name=archive.stem
        times=z["t_pose"][22:33];poses=z["pos"];points=z["point"]
        for i in np.flatnonzero(z["hit"]):
            p=poses[i,22:33].astype(float)
            for k in range(1,len(p)):
                if p[k,3:7]@p[k-1,3:7]<0:p[k,3:7]*=-1
            q=CubicSpline(times,p)(z["t_hit"][i]);q[3:7]/=np.linalg.norm(q[3:7])
            d.qpos[:]=m.qpos0;d.qpos[:7]=q[:7];d.qpos[joints]=q[7:];mujoco.mj_kinematics(m,d)
            loc=(points[i]-d.site_xpos[site])@d.site_xmat[site].reshape(3,3)
            margin=float(np.min(normals@loc[[0,2]]-edges))
            side=("fh" if loc[1]>np.mean(faces) else "bh") if margin>=0 else "rim"
            records.append(dict(row=int(z["row"][i]),rep=int(z["rep"][i]),record=name,face=side,edge_margin_m=margin,
                                normal_offset_from_mid_m=loc[1]-np.mean(faces),legal=int(z["legal"][i])))
with (arg.out/"physical_racket_face.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,list(records[0]),lineterminator="\n");w.writeheader();w.writerows(records)
for row in (223363,132640):
    from collections import Counter
    print(row,[(k,dict(Counter(i["face"] for i in records if i["record"]==k and i["row"]==row and i["legal"]))) for k in ["motion_assigned","motion_stand_forehand_video","motion_step_backhand","ik_motion_step_backhand"]])
