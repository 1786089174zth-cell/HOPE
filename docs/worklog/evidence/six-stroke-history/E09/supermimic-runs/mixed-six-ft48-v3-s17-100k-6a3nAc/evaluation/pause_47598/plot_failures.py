from pathlib import Path
import collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager,pyplot as plt
from matplotlib.patches import Rectangle
from replay_geometry import *
out=Path(__file__).resolve().parent
rec=[r for r in rows(out/'ft48_balls.csv') if r['hand']=='forehand'];cnt=collections.Counter(r['fault'] for r in rec)
impact=[r for r in rows(out/'contact_counterfactuals.csv') if num(r,'stream')==0 and int(num(r,'family'))%2==0]
font=font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
font_manager.fontManager.addfont(font.get_file());plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
fig,(a,b)=plt.subplots(1,2,figsize=(12.1,5.9),dpi=150,gridspec_kw={'width_ratios':[.86,1.4]})
fig.subplots_adjust(left=.154,right=.96,top=.765,bottom=.22,wspace=.31)
ink='#172f41';muted='#465e69'
fig.text(.037,.931,'正手回球去了哪里？',size=20,weight='bold',color=ink)
fig.text(.038,.857,'第 47,598 轮  ·  FT48 固定目标仿真  ·  1,002 次正手来球，811 次触拍，73 次合法落台',size=11,color=muted)
group=[('没碰到拍面',cnt['outside_blade']+cnt['no_plane_crossing']+cnt['no_window'],'#758492'),('回球方向向后',cnt['backward'],'#a95639'),('到网前已降到台高',cnt['short_of_net'],'#ce7b40'),('过网高度不足',cnt['net_too_low'],'#a06182'),('飞出边线',cnt['wide'],'#5d69ad'),('飞出底线',cnt['long'],'#6a5496'),('合法落台',cnt['legal'],'#0c7a65')]
assert sum(q[1] for q in group)==len(rec)
y=np.arange(len(group))
a.barh(y,[q[1] for q in group],color=[q[2] for q in group],height=.61)
a.set_yticks(y,[q[0] for q in group]);a.invert_yaxis();a.set_xlim(0,460)
for i,q in enumerate(group):a.text(q[1]+7,i,str(q[1]),va='center',color=ink)
a.set_title('每球只计一次',loc='left',weight='bold',color=ink,pad=10)
a.set_xlabel('来球数');a.set_axisbelow(True);a.grid(axis='x',color='#e4eaed')
b.add_patch(Rectangle((EDGE,CENTER_Y-HALFW),FAR-EDGE,2*HALFW,facecolor='#e3eeee',edgecolor='#4c7a82',lw=1.3,zorder=0))
b.plot([NET,NET],[CENTER_Y-HALFW,CENTER_Y+HALFW],color='#1e5758',lw=2.3)
b.plot([EDGE,FAR],[CENTER_Y,CENTER_Y],lw=.6,color='white',zorder=0)
allxy=np.array([[num(r,'landing_x'),num(r,'landing_y')] for r in impact])
for reasons,col,tag in [(('short_of_net','backward'),'#c57743','未到网或向后'),(('net_too_low',),'#a06182','过网高度不足'),(('wide','long'),'#5d69ad','出台'),(('legal',),'#0c7a65','合法落台')]:
    take=np.array([r['fault'] in reasons for r in impact]);points=allxy[take]
    b.scatter(points[:,0],points[:,1],s=11,alpha=.70,c=col,label=tag,edgecolors='none',rasterized=True)
b.set_xlim(min(0,allxy[:,0].min()-.1),max(3.6,allxy[:,0].max()+.1))
b.set_ylim(min(-1.3,allxy[:,1].min()-.1),max(.75,allxy[:,1].max()+.1))
b.set_aspect('equal',adjustable='datalim')
b.set_title('触拍后，球首次下降至台面高度的位置',loc='left',weight='bold',color=ink,pad=10)
b.annotate('回球方向',xy=(.23,.97),xytext=(.015,.97),xycoords='axes fraction',va='top',color=muted,fontsize=8,arrowprops={'arrowstyle':'->','color':muted})
b.set_xlabel('纵向位置 x（米）');b.set_ylabel('横向位置 y（米）')
b.legend(ncol=2,loc='upper center',bbox_to_anchor=(.55,-.17),frameon=False,fontsize=8.7,columnspacing=1,handlelength=1)
for ax in (a,b):
    for side in ('left','bottom'):ax.spines[side].set_color('#c9d5da')
    ax.tick_params(length=2,colors=muted);ax.set_axisbelow(True)
fig.text(.038,.052,'左图包含挥空。右图只画触拍球。台外的点表示球穿过台面高度的位置。深色竖线为球网，右侧为对方半台。',fontsize=10,color=muted)
fig.savefig(out/'forehand_failures.png',facecolor='white')
