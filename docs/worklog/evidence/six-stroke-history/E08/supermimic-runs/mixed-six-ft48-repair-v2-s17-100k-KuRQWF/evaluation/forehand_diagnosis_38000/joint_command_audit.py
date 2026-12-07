"""At physical contact compare the measured and requested joint poses under the same pelvis pose."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
import mujoco
from impact_audit import at,numeric,unit,plane_error,xyz

ap=argparse.ArgumentParser()
ap.add_argument("package",type=Path)
ap.add_argument("output",type=Path)
ap.add_argument("cases",nargs="+")
arg=ap.parse_args()
sys.path.insert(0,str(arg.package))
import train
from supermimic_hope import a3
model,_=a3.build_model()
data=mujoco.MjData(model)
joint_addr=model.jnt_qposadr[[model.joint(name).id for name in a3.JOINTS]]
arm=[j for j,name in enumerate(a3.JOINTS) if name.startswith("right_") and any(s in name for s in ("shoulder","elbow","wrist"))]
assert len(arm)==7
site=model.site("right_racket").id
records=[]
for case in arg.cases:
    name,directory=case.split("=",1)
    p=Path(directory)
    rows=json.loads((p/"pp_physical_ball_report.json").read_text())["rows"]
    r=json.loads((p/"pp_rally_report.json").read_text())
    side={i:k for k,g in r["physical_evidence_by_planner_side"]["by_side"].items() for i in g["shot_ids"]}
    plant=numeric(p/"pp_mujoco_plant.csv",["wall_time_ns",*xyz("base_"),*["base_q"+c for c in "wxyz"],
                                         *["q_"+n for n in a3.JOINTS]])
    runner=numeric(p/"pp_runner_trace.csv",["wall_time_ns",*xyz("target_"),*xyz("target_v"),*["des_"+n for n in a3.JOINTS]])
    ball=numeric(p/"pp_ball_trajectories.csv",["wall_time_ns","shot_id","active","racket_contact_count"])
    for row in rows:
        if len(row["racket_events"])!=1:
            continue
        i=row["shot_id"]
        group=ball[(ball[:,1]==i)&(ball[:,2]>0)]; j=np.flatnonzero(group[:,3]>0)[0]
        t=(group[j-1,0]+group[j,0])/2
        actual=at(t,plant)
        command=at(t,runner,False); target,velocity,desired_q=np.split(command,[3,6])
        base,q_meas=actual[:7],actual[7:]
        q_arm=q_meas.copy();q_arm[arm]=desired_q[arm]
        item=dict(model=name,shot=i,side=side[i],legal=int(row["landing_pass"]),
                  target_y=target[1],target_z=target[2],pelvis_x=base[0],pelvis_y=base[1],pelvis_z=base[2],
                  arm_tracking_rms_rad=np.mean((q_meas[arm]-desired_q[arm])**2)**.5)
        for label,qs in (("measured",q_meas),("commanded_arm",q_arm),("commanded_all",desired_q)):
            data.qpos[:3],data.qpos[3:7],data.qpos[joint_addr]=base[:3],unit(base[3:]),qs
            mujoco.mj_kinematics(model,data)
            normal=data.site_xmat[site].reshape(3,3)[:,1]
            item[label+"_angle_deg"]=plane_error(normal,velocity)
        records.append(item)
with arg.output.open("w",newline="") as f:
    writer=csv.DictWriter(f,list(records[0]),lineterminator="\n")
    writer.writeheader();writer.writerows(records)
