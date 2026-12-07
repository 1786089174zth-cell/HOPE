"""Plot recorded results for the live-Gate3 benchmark and the broader paired test."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

parser=argparse.ArgumentParser()
parser.add_argument("diagnostics",type=Path)
parser.add_argument("legacy",type=Path)
a=parser.parse_args()
d=a.diagnostics
ev=d.parent
four=a.legacy
six=ev/"gate3_38000_fixed_home100"/"rally"
scenes=[("教授 FT48 · 0.58 m",d/"ft48_station058_control"),
        ("六动作 45,000 · 0.58 m",d/"six_45000_station058"),
        ("六动作 38,000 · 0.58 m",d/"six_station058"),
        ("六动作 45,000 · 0.50 m",d/"six_45000_station050"),
        ("六动作 38,000 · 0.50 m",six),
        ("四动作 35,866 · 0.50 m",four)]
counts=[]
for name,path in scenes:
    rows=json.loads((path/"pp_physical_ball_report.json").read_text())["rows"]
    counts.append((sum(x["contact_pass"] for x in rows),sum(x["landing_pass"] for x in rows)))
with (ev/"heldout_45000.csv").open() as f:
    held=[x for x in csv.DictReader(f) if x["mode"]=="delayed"]
outcomes=[sum(not x["first_lead_s"] for x in held),
          sum(bool(x["first_lead_s"]) and x["mesh_contact"]=="0" for x in held),
          sum(x["mesh_contact"]=="1" and x["legal_return"]=="0" for x in held),
          sum(x["legal_return"]=="1" for x in held)]
assert len(held)==sum(outcomes)==192
plt.rcParams.update({"font.family":"Noto Sans CJK JP","axes.unicode_minus":False,"font.size":11})
fig=plt.figure(figsize=(12.4,6.05),facecolor="white",dpi=160)
gs=fig.add_gridspec(1,2,left=.17,right=.975,bottom=.22,top=.77,wspace=.91,width_ratios=[1,1])
ax=fig.add_subplot(gs[0,0]); bx=fig.add_subplot(gs[0,1])
fig.text(.055,.945,"同一套六动作策略有两类不同的失球",fontweight="bold",fontsize=18,color="#172d45")
fig.text(.055,.874,"固定连续发球和多轨迹留出题分别计分。每根柱的数值都是球数。",fontsize=11,color="#465b70")
for axis,title in [(ax,"固定发球  ·  每组 100 球"),(bx,"六动作 45,000  ·  留出 192 球")]:
    axis.set_title(title,loc="left",pad=12,fontsize=12,fontweight="bold",color="#19344a")
    axis.spines[["top","right","left"]].set_visible(False)
    axis.spines["bottom"].set_color("#cdd9e2")
    axis.tick_params(axis="both",length=0,labelcolor="#385267",pad=5)
    axis.grid(axis="x",color="#e5edf2",linewidth=.8)
    axis.set_axisbelow(True)
    axis.invert_yaxis()
    axis.set_xlabel("球数",loc="right",fontsize=10,color="#557080")

hit_color,land_color="#a5b8c8","#107c70"
for y,(contacts,legal) in enumerate(counts):
    ax.barh(y-.16,contacts,height=.26,color=hit_color)
    ax.barh(y+.16,legal,height=.26,color=land_color)
    ax.text(contacts+1.4,y-.16,str(contacts),va="center",fontsize=10,color="#345269")
    ax.text(legal+1.4,y+.16,str(legal),va="center",fontsize=10,color="#0b6158")
ax.set_yticks(range(len(scenes)),[s[0] for s in scenes]); ax.set_xlim(0,112)
ax.set_xticks([0,25,50,75,100])
ax.legend(handles=[Patch(color=hit_color,label="有效触拍"),Patch(color=land_color,label="合法上台")],
          loc="upper left",bbox_to_anchor=(0,-.16),frameon=False,ncol=2,fontsize=10,borderaxespad=0)

for y,(n,color) in enumerate(zip(outcomes,["#a6afb8","#d4a158","#c96a52",land_color])):
    bx.barh(y,n,height=.54,color=color)
    bx.text(n+1.5,y,str(n),va="center",color="#19344a",fontsize=11)
bx.set_yticks(range(4),["收不到首包","有首包，未触拍","已触拍，未合法上台","合法上台"])
bx.set_xlim(0,78); bx.set_xticks([0,20,40,60])
fig.text(.055,.035,"左图按 Gate3 的向前触拍和对面首次合法落台判定。右图按球拍网格碰撞和落点判定。",fontsize=9,color="#4b6578")
fig.savefig(d/"gate3_and_heldout.png",facecolor=fig.get_facecolor())
