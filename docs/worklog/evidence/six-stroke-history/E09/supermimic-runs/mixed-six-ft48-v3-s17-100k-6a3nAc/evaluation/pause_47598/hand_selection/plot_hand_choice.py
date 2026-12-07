"""Show the incoming strike targets of the exact FT48 sample and the paired hand-command test."""
from pathlib import Path
import csv,sys,runpy
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.ticker import MultipleLocator
from matplotlib.lines import Line2D
out=Path(__file__).resolve().parent
root=out.parent
package=Path(sys.argv[1])
six=runpy.run_path(str(package/'supermimic_hope/core/mixed_six.py'))
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def write(p,rs):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]),lineterminator='\n')
        w.writeheader();w.writerows(rs)
video=[int(r['row']) for r in read(root/'video_examples.csv') if r['source']=='ft48']
sample=read(root/'ft48_balls.csv')
ids=np.array([int(r['row']) for r in sample])
with np.load(six['FT48']) as z:
    pos=z['target_position_offset'];old=z['family'];q=z['qualified'];new=six['styles'](pos[:,1])
    assert np.array_equal(new[ids],[int(r['family']) for r in sample])
    mismatch=(old%2)!=(new%2)
    assert np.all(old[mismatch&q]==1) and np.all(new[mismatch&q]==0)
    own=[dict(video_ball=k+1,raw_row=i,x_m=float(pos[i,0]),y_m=float(pos[i,1]),z_m=float(pos[i,2]),
              original_family=int(old[i]),original_stroke=['stand_forehand','stand_backhand','step_forehand','step_backhand'][old[i]],
              raw_planner_side=int(z['planner_side'][i]),current_family=int(new[i]),current_stroke=six['NAMES'][new[i]],
              notice_s=float(z['time_to_strike'][i]),**{key+'_'+axis:float(z[key][i,j]) for key in ('target_velocity','incoming_velocity','incoming_spin') for j,axis in enumerate('xyz')})
         for k,i in enumerate(video)]
    write(out/'ft48_video_rows.csv',own)
    print('qualified rows',int(q.sum()),'changed',int(sum(q&mismatch)),'sample attempts',len(ids),'changed attempts',int(mismatch[ids].sum()),'unique changed',len(set(ids[mismatch[ids]])))
font=font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
font_manager.fontManager.addfont(font.get_file())
plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
ink='#183c4a';muted='#48656f';fh='#227d75';bh='#637fa5';changed='#cb6b2b'
fig,(a,b)=plt.subplots(1,2,figsize=(12.2,5.35),dpi=150,gridspec_kw={'width_ratios':[1.6,1]})
fig.subplots_adjust(left=.076,right=.966,top=.78,bottom=.235,wspace=.38)
fig.text(.032,.925,'正反手是在机器人这一端的击球平面上划分的',fontsize=18,weight='bold',color=ink)
fig.text(.033,.856,'第 47,598 轮  ·  FT48 固定目标题库  ·  图中编号对应正手慢放里的四个球',fontsize=10.4,color=muted)
a.axvspan(-.34,-.275,color='#fbecd9',zorder=0)
m=mismatch[ids];groups=[(~m&(new[ids]%2==1),bh,'两套都判反手'),(~m&(new[ids]%2==0),fh,'两套都判正手'),(m,changed,'教授反手 / 六动作正手')]
for g,col,lab in groups:
    a.scatter(pos[ids[g],1],pos[ids[g],2],s=9,c=col,alpha=.5,edgecolors='none',label=lab,zorder=2)
a.axvline(-.34,ls='--',lw=1.35,color='#7a3964',zorder=3)
a.axvline(-.275,ls='-',lw=1.35,color='#a34e11',zorder=3)
for k,(i,offset) in enumerate(zip(video,[(-18,23),(10,16),(9,15),(-9,-28)]),1):
    x,z=pos[i,1],pos[i,2]
    a.scatter(x,z,marker='o',s=53,color='white',edgecolor=ink,linewidth=1.6,zorder=4)
    a.annotate(str(k),(x,z),xytext=offset,textcoords='offset points',fontsize=10,color='white',weight='bold',ha='center',va='center',
               bbox=dict(boxstyle='circle,pad=.2',fc=ink,ec='none'),arrowprops=dict(arrowstyle='-',color=ink,lw=.85),zorder=5)
a.set_xlim(.70,-.95);a.set_ylim(.75,1.75);a.yaxis.set_major_locator(MultipleLocator(.2))
a.set_xlabel('击球点横向 y（米）     机器人左侧 ←             → 机器人右侧',fontsize=10)
a.set_ylabel('击球点离地高度 z（米）')
a.set_title('机器人面向球台时看到的位置',loc='left',fontsize=12.5,weight='bold',color=ink,pad=9)
a.legend(loc='lower center',bbox_to_anchor=(.5,-.29),frameon=False,ncol=3,fontsize=8.4,handletextpad=.25,columnspacing=.9)
stats=[r for r in read(out/'same_ball_summary.csv') if r['group']=='disputed_band' and r['command']!='repeat_assigned']
lab=['当前原地正手','原地反手','跨步反手','左移重心反手']
vals=[int(r['legal']) for r in stats]
b.barh(np.arange(4),vals,height=.55,color=[fh,bh,bh,bh])
b.set_yticks(np.arange(4),lab,fontsize=9.5);b.invert_yaxis();b.set_xlim(0,48);b.set_xticks([0,10,20,30,40])
for k,n in enumerate(vals):b.text(n+.8,k,f'{n}/108',va='center',color=ink,fontsize=10)
b.set_title('分界区 108 道题的同球换手结果',loc='left',fontsize=12.5,weight='bold',color=ink,pad=9)
b.set_xlabel('108 道不同来球中的合法落台数',fontsize=10)
for ax in (a,b):
    ax.set_axisbelow(True);ax.grid(axis='y' if ax is a else 'x',color='#e0e8e8',lw=.7)
    for s in ('bottom','left'):ax.spines[s].set_color('#b6c7c9')
    ax.tick_params(length=3,colors=muted)
fig.text(.033,.028,'阴影宽 6.5 厘米。两端虚线是教授分界（−0.34 米），实线是六动作分界（−0.275 米）。右图中每道题在各动作下使用相同初态。'.replace('两端虚线','虚线'),fontsize=9.7,color=muted)
fig.savefig(out/'incoming_targets_and_hand_choice.png',facecolor='white')
