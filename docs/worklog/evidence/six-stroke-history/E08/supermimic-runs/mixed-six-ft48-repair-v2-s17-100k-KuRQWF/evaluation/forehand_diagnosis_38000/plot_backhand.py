"""Plot the measured face angle around the same 19 backhand impacts at station 0.58."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap=argparse.ArgumentParser()
ap.add_argument("diagnostics",type=Path)
path=ap.parse_args().diagnostics
def load(name):
    with (path/name).open() as f:
        return {int(r["shot"]):r for r in csv.DictReader(f)}

six=load("impact_six_45000_058.csv")
prof=load("impact_professor_058.csv")
shots=[i for i,r in prof.items() if abs(float(r["target_y"])+.7625+.26)<.005]
matched=[i for i in shots if i in six]
assert len(shots)==20 and len(matched)==19 and all(six[i]["side"]==prof[i]["side"]=="backhand" for i in matched)
t=[-40,-20,0,20,40,60,80]
fields=["plane_error_deg" if v==0 else f"face_{v}ms_deg" for v in t]
plt.rcParams.update({"font.family":"Noto Sans CJK JP","axes.unicode_minus":False,"font.size":11})
fig,ax=plt.subplots(figsize=(8.6,4.8),dpi=170,facecolor="white")
fig.subplots_adjust(left=.12,right=.96,top=.77,bottom=.23)
fig.text(.07,.935,"同一批反手球，拍面在触球前就已偏离",color="#18344b",size=16,weight="bold")
fig.text(.07,.865,"教授标准站位 0.58 m，两者都触拍的 19 球，横向目标约 −0.26 m。",size=11,color="#4b6275")
ax.axvline(0,lw=1.25,ls="--",color="#738492")
for rows,label,colour in ((six,"六动作 45,000","#bc5a45"),(prof,"教授 FT48","#11756c")):
    matrix=np.array([[float(rows[i][k]) for k in fields] for i in matched])
    med=np.median(matrix,axis=0)
    lo,hi=np.quantile(matrix,[.25,.75],axis=0)
    ax.fill_between(t,lo,hi,color=colour,alpha=.13,lw=0)
    ax.plot(t,med,"o-",color=colour,linewidth=2.3,ms=4.5,label=label)
    index=t.index(0)
    ax.annotate(f"{med[index]:.1f}°",(0,med[index]),xytext=(5,8),textcoords="offset points",color=colour,fontsize=10.5)
ax.set_xlim(-44,84); ax.set_xticks(t); ax.set_ylim(0,90); ax.set_yticks([0,15,30,45,60,75,90])
ax.legend(frameon=False,loc="center right")
ax.set_xlabel("相对于实际触拍的时间（毫秒）"); ax.set_ylabel("拍面法向与指令的夹角（度）")
ax.grid(axis="y",color="#e4ecef",lw=.75);ax.set_axisbelow(True)
ax.spines[["top","right"]].set_visible(False); ax.spines[["bottom","left"]].set_color("#bccbd4")
ax.tick_params(colors="#415c6f",length=3)
fig.text(.07,.047,"折线为中位数，阴影为中间 50% 的球。0° 表示拍面与该球的指令对齐，拍面两侧按等价处理。",fontsize=9,color="#567082")
fig.savefig(path/"backhand_face_45000.png")
