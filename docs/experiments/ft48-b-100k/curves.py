"""Export the local W&B-source metrics for two runs. Pass current and previous metrics.jsonl."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, FuncFormatter

ap=argparse.ArgumentParser()
ap.add_argument("current",type=Path)
ap.add_argument("previous",type=Path)
ap.add_argument("--out",type=Path,default=Path("."))
args=ap.parse_args()
dest=args.out
groups={"FT48":["ft48_interior","ft48_edge"],"Streaming":["native_stream"],"Overall":["ft48_interior","ft48_edge","native_stream"]}
count_keys=("attempts","contacts","legal_returns")
series={}
rewards={}
for label,source in [("FT48-B",args.current),("Previous six-stroke",args.previous)]:
    rows=[json.loads(line) for line in source.open()]
    name="current" if label=="FT48-B" else "previous"
    assert all(b["iteration"]-a["iteration"]==25 for a,b in zip(rows,rows[1:]))
    cols=sorted({k for row in rows for k in row if k.startswith("reward/")})
    reward_keys=["collect/reward_per_s","policy/imagined_reward_per_s",*cols]
    with (dest/"data"/f"{name}-training.csv").open("w") as f:
        w=csv.writer(f);w.writerow(["iteration",*reward_keys,*[f"{g}/{k}" for g in groups for k in (*count_keys,"contact_rate","legal_rate","legal_given_contact")]])
        series[label]=[]
        for row in rows:
            record=[row["iteration"],*[row.get(k,"") for k in reward_keys]]
            counts={}
            for g,parts in groups.items():
                n,h,l=[sum(row[p+"/"+k] for p in parts) for k in count_keys]
                assert 0<=l<=h<=n
                counts[g]=(n,h,l);record.extend([n,h,l,h/n if n else "",l/n if n else "",l/h if h else ""])
            n,h,l=counts["Overall"]
            if n:assert abs(l/n-row["task/physical_legal_return_rate"])<1e-6
            w.writerow(record);series[label].append((row["iteration"],counts))
    rewards[label]=(rows,reward_keys)
colors=["#156691","#c25a26"]
def finish(fig,axes,title,name):
    fig.suptitle(title,fontsize=16,fontweight="bold")
    for ax in np.asarray(axes).reshape(-1):
        ax.grid(alpha=.18); ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{x/1000:g}k" if x else "0"))
        ax.set_xlabel("Training iteration")
    handles,labels=np.asarray(axes).flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.5,.95),ncol=2,frameon=False)
    fig.tight_layout(rect=(0,0,1,.86));fig.savefig(dest/"figures"/name,dpi=155,bbox_inches="tight");plt.close(fig)
def windows(rows):
    bins={}
    for row in rows:
        step=row[0] if isinstance(row,tuple) else row["iteration"]
        bins.setdefault(step//500,[]).append(row)
    return bins.values()
for limit,name in [(100000,"training-outcomes.png"),(15000,"training-first-15k.png")]:
    fig,axes=plt.subplots(3,3,figsize=(14,9),sharex=True,sharey=True)
    for col,g in enumerate(groups):
        for idx,(label,rows) in enumerate(series.items()):
            for k,(num,den) in enumerate([(1,0),(2,0),(2,1)]):
                x=[];y=[]
                for block in windows([v for v in rows if v[0]<limit]):
                    sums=np.sum([v[1][g] for v in block],axis=0);x.append(block[-1][0]);y.append(sums[num]/sums[den] if sums[den] else np.nan)
                ax=axes[k,col];ax.plot(x,y,color=colors[idx],label=label,lw=1.7);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_ylim(0,1)
        axes[0,col].set_title(g)
    for ax,lab in zip(axes[:,0],["Contact / attempts","Legal / attempts","Legal / contacts"]):ax.set_ylabel(lab)
    finish(fig,axes,"Training outcomes · count-weighted 500-iteration bins",name)
def reward_plot(keys,titles,name):
    fig,axes=plt.subplots((len(keys)+1)//2,2,figsize=(12,3.7*((len(keys)+1)//2)),squeeze=False)
    for ax,k,title in zip(axes.flat,keys,titles):
        for idx,(label,(rows,available)) in enumerate(rewards.items()):
            if k not in available:continue
            blocks=list(windows(rows));ax.plot([v[-1]["iteration"] for v in blocks],[np.mean([r[k] for r in v if k in r]) for v in blocks],color=colors[idx],label=label,lw=1.6)
        ax.set_title(title)
    finish(fig,axes,"Reward · mean of logged values per 500 iterations",name)
reward_plot(["collect/reward_per_s","policy/imagined_reward_per_s"],["Rollout reward per second","Imagined reward per second"],"reward.png")
ks=["stroke_imitation","stroke_waist_imitation","ball_proximity","causal_return","landing","direct_action"]
reward_plot(["reward/"+k for k in ks],ks,"reward-components.png")
