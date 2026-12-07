"""Plot paired face-error measurements when changing the time of stroke selection."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

directory=Path(__file__).resolve().parent
cases=[
    ("六动作 · 原锁定时机","impact_six_45000_058.csv","#a44a36"),
    ("六动作 · 提前锁定","impact_six_45000_058_immediate.csv","#085b9d"),
    ("教授 FT48","impact_professor_058.csv","#258276"),
]
with (directory/"lock_timing_control_45000.csv").open() as f:
    ids={int(r["shot_id"]) for r in csv.DictReader(f)
         if float(r["launch_y_relative_m"])==-.26 and r["delayed_raw_touch"]==r["immediate_raw_touch"]=="1"}
assert len(ids)==19
times=[-40,-20,0,20,40,60,80]
fields=["plane_error_deg" if t==0 else f"face_{t}ms_deg" for t in times]
plt.rcParams.update({"font.family":"Noto Sans CJK JP","axes.unicode_minus":False,"font.size":11})
fig,ax=plt.subplots(figsize=(8.5,5),dpi=170)
fig.subplots_adjust(left=.12,right=.95,top=.77,bottom=.22)
fig.text(.07,.925,"同一份六动作权重，提前锁定后触球拍面更接近指令",fontsize=16,weight="bold",color="#17364b")
fig.text(.07,.855,"标准站位 0.58 m，横向目标约 −0.26 m。三组都触拍的 19 球按触拍时刻对齐。",fontsize=10.5,color="#506879")
ax.axvline(0,ls="--",color="#8b9aab",lw=1)
for i,(label,source,color) in enumerate(cases):
    with (directory/source).open() as f:
        records={int(r["shot"]):r for r in csv.DictReader(f)}
    values=np.array([[float(records[s][k]) for k in fields] for s in sorted(ids)])
    med=np.median(values,axis=0)
    q1,q3=np.quantile(values,[.25,.75],axis=0)
    ax.fill_between(times,q1,q3,color=color,alpha=.10,lw=0)
    ax.plot(times,med,"o-",color=color,lw=2.4,ms=4,label=label)
    offsets=[(5,8),(5,9),(5,-1)]
    ax.annotate(f"{med[2]:.1f}°",(0,med[2]),xytext=offsets[i],textcoords="offset points",fontsize=10,weight="bold",color=color)
ax.set_xlim(-44,84);ax.set_xticks(times);ax.set_ylim(-2,90);ax.set_yticks([0,15,30,45,60,75,90])
ax.set_xlabel("相对于实际触拍的时间（毫秒）");ax.set_ylabel("拍面法向与指令夹角（度）")
ax.grid(axis="y",color="#e3ecef",lw=.8);ax.set_axisbelow(True)
ax.tick_params(colors="#456173");ax.spines[["top","right"]].set_visible(False)
ax.spines[["left","bottom"]].set_color("#c0cbd4")
ax.legend(loc="center right",frameon=False,bbox_to_anchor=(.99,.59))
fig.text(.07,.049,"折线为中位数，阴影为中间 50% 的球。0° 表示对齐，计算夹角时拍面两侧等价。",fontsize=9,color="#526d7e")
fig.savefig(directory/"lock_timing_backhand_45000.png",facecolor="white")
