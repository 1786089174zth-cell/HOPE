"""Recheck every accepted family for the seven reviewed questions on the unmodified project mesh scorer."""
import csv
import sys
from pathlib import Path

import numpy as np
import torch

tools_dir, root, config = map(Path,sys.argv[1:4])
sys.path.insert(0,str(tools_dir))
from verify_six_bank import (Clocks, DIAGNOSTIC_ROWS, NAMES_ZH, STAMPS, STRIKE_FRAME,
    a3, blade_outline, compile_native, load_questions, mujoco, score)
from scipy.interpolate import CubicSpline

with torch.inference_mode():
    torch.set_num_threads(1)
    clocks = Clocks(config,compile_native(root/"build"),2)
    data,_ = load_questions()
    q_by_row = {int(r):i for i,r in enumerate(data["row"]) if data["split"][i]==0}
    records=[]
    model=mujoco.MjModel.from_xml_path(str(a3.GATE3_XML)); md=mujoco.MjData(model)
    poly,mid = blade_outline(model)
    site=model.site(a3.RACKET_SITE).id
    addr=model.jnt_qposadr[[model.joint(j).id for j in a3.JOINTS]]
    with np.load(root/"results/train_verified.npz") as z:
        for f in range(6):
            use=(z["family"]==f)&np.isin(z["raw"],DIAGNOSTIC_ROWS)
            raw=z["raw"][use]
            if not len(raw):continue
            idx=[q_by_row[int(r)] for r in raw]
            correction=np.column_stack((z["waist"][use],z["delta_q"][use],z["delta_dq"][use]))
            q=data["question"][idx]
            states=clocks.adapted(f,correction,STRIKE_FRAME+STAMPS).cpu().numpy()
            mesh={"touch":np.zeros((len(raw),1),bool),"touch_time":np.full((len(raw),1),np.nan)};paired={}
            score(STAMPS*.02,states,np.full(len(raw),f),q[:,:3],q[:,3:6],q[:,6:9],np.zeros(1),1.95,
                  mesh_result=mesh,paired=paired,arrival_offset=q[:,9],table_y=-.34)
            for j,row in enumerate(raw):
                assert mesh["legal"][j,0]
                t=mesh["touch_time"][j,0];age=t-q[j,9]
                vin,spin=q[j,3:6],q[j,6:9]
                acc=[0,0,-9.81]-.12453915600992894*np.linalg.norm(vin)*vin+.00379260504480258*np.cross(spin,vin)
                ball=q[j,:3]+age*vin+.5*age**2*acc
                pose=np.column_stack((states[j,:,:7],states[j,:,13:44])).astype(float)
                for k in range(1,len(pose)):
                    if pose[k,3:7]@pose[k-1,3:7]<0:pose[k,3:7]*=-1
                sample=CubicSpline(STAMPS*.02,pose,axis=0)(t);sample[3:7]/=np.linalg.norm(sample[3:7])
                md.qpos[:]=model.qpos0;md.qpos[:7]=sample[:7];md.qpos[addr]=sample[7:];mujoco.mj_kinematics(model,md)
                local=(ball-md.site_xpos[site])@md.site_xmat[site].reshape(3,3)
                face=1 if local[1]>mid else -1
                assert face==(1 if f%2==0 else -1)
                edge=(poly[:,:2]@local[[0,2]]-poly[:,2]).min()
                assert edge>=.001-1e-6
                x,y=paired["xy"][j,0]
                records.append((row,NAMES_ZH[f],"正手面" if face>0 else "反手面",t,edge,x,y,int(mesh["legal"][j,0])))
    path=root/"results/review_mesh_replay.csv"
    with path.open("w",encoding="utf-8-sig",newline="") as out:
        w=csv.writer(out,lineterminator="\n");w.writerow(["题号","动作","实际触球面","相对击球时刻_s","球心投影拍边余量_m","落点x_m","落点y_m","合法落台"]);w.writerows(sorted(records))
    for r in records:
        if int(r[0]) in (132640,223363) and r[1] in ("右移重心正手（平滑版）","原地正手"):print(r)
    print("Named physical face and legal return checks:",len(records),flush=True)
    import hashlib
    import json
    import os
    report = root/"results/summary.md"
    heading = "## 之前两道争议球的新增解"
    text = report.read_text().split("\n"+heading)[0].rstrip()
    text += ("\n\n"+heading+"\n\n"
        "原地正手在题 132640 上仍未通过。本次跨步反手和右移重心正手（平滑版）都能合法回球。"
        "题 223363 同时有原地正手与三种反手的合格解。用原版评估器重放时，"
        "这两条新找到的正手参考都由球拍正面触球后落到对方台上。"
        "[七道题的逐动作拍面、触拍时刻与落点](review_mesh_replay.csv)\n")
    tmp=report.with_suffix(".tmp")
    tmp.write_text(text);os.replace(tmp,report)
    receipt_path=root/"results/receipt.json"
    receipt=json.loads(receipt_path.read_text())
    receipt["additional_named_face_and_return_checks"]=len(records)
    for item in [report,path]:
        receipt["output_sha256"][item.name]=hashlib.sha256(item.read_bytes()).hexdigest()
    tmp=receipt_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(receipt,indent=2));os.replace(tmp,receipt_path)
