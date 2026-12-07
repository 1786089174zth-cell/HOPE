"""Create the contact-replay figure and compact summaries of controlled comparisons."""
import csv
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager,pyplot as plt
from matplotlib.ticker import MultipleLocator
p=Path(__file__).resolve().parent
def data(name):
    with (p/name).open() as f:return list(csv.DictReader(f))
def save(name,rows):
    with (p/name).open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
imp=[r for r in data('contact_counterfactuals.csv') if float(r['stream'])==0 and int(float(r['family']))%2==0]
tim=data('paired_notice.csv')
joints=data('joint_substitutions.csv')
jointrows=[]
for teacher in (True,False):
    group=[r for r in joints if bool(int(r['teacher']))==teacher]
    for key in ('measured','base','waist','shoulder','elbow','wrist','wrist_yaw','arm','waist_arm','all_reference',
                'command_face','wrist_pd','arm_pd','waist_arm_pd'):
        jointrows.append(dict(certified_teacher=int(teacher),replacement=key,physical_mesh_contacts=len(group),
              median_face_error_deg=round(float(np.median([float(r[key+'_face_error']) for r in group])),3),
              legal_at_fixed_impact=sum(int(r[key+'_legal']) for r in group)))
save('joint_summary.csv',jointrows)
timing=[]
for key in ('original','at_least_600ms','at_least_800ms','original_repeat'):
    g=[r for r in tim if r['timing']==key]
    assert len(g)==384
    timing.append(dict(timing=key,trials=len(g),median_notice_s=float(np.median([float(r['lead_s']) for r in g])),
                       mesh_contact=sum(int(r['mesh_contact']) for r in g),mesh_legal=sum(int(r['mesh_legal']) for r in g),
                       training_contact=sum(int(r['training_contact']) for r in g),training_legal=sum(int(r['training_legal']) for r in g)))
save('timing_summary.csv',timing)
f=font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
font_manager.fontManager.addfont(f.get_file())
plt.rcParams.update({'font.family':f.get_name(),'font.size':10.5,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
fig,(a,b)=plt.subplots(1,2,figsize=(11.1,4.85),dpi=158,gridspec_kw={'width_ratios':[1.1,1]})
fig.subplots_adjust(left=.13,right=.969,top=.74,bottom=.206,wspace=.38)
ink='#183a4b'; teal='#00796d'; muted='#4d6472'
fig.text(.035,.925,'FT48 固定目标正手的触拍回放',size=18,color=ink,weight='bold')
fig.text(.035,.845,'第 18,500 轮在线策略   ·   959 次正手来球   ·   651 次首次触拍',fontsize=10.5,color=muted)
keys=['measured','velocity_only','face_pitch_only','face_yaw_only','face_only','both']
labels=['原始触拍','只改拍速向量','只改拍面仰角','只改拍面水平角','校正整个拍面','同时校正拍面和拍速']
counts=[sum(int(r[k]) for r in imp) for k in keys]
a.barh(range(len(keys)),counts,color=['#8496a4','#8496a4','#8496a4','#448b9a',teal,'#195366'],height=.62)
a.set_yticks(range(len(keys)),labels=labels,fontsize=9.5);a.invert_yaxis()
a.set_xlim(0,705);a.set_xticks([0,150,300,450,600])
a.set_xlabel('651 次触拍中的合法落台数',labelpad=6)
a.set_title('保持来球与触拍位置相同',loc='left',size=12,weight='bold',pad=11,color=ink)
for i,n in enumerate(counts):a.text(n+9,i,str(n),va='center',fontsize=11,color=ink)
a.grid(axis='x',color='#e1e8eb',linewidth=.7);a.set_axisbelow(True)
palette={0:('#386aa5','原地正手'),2:('#ba7335','视频正手'),4:('#198173','右移重心正手')}
for fam,(color,label) in palette.items():
    sel=[r for r in imp if int(float(r['family']))==fam]
    b.scatter([float(r['wanted_yaw_deg']) for r in sel],[float(r['face_yaw_deg']) for r in sel],
              s=11,alpha=.52,linewidth=0,label=label,color=color)
xr=np.array([float(r['wanted_yaw_deg']) for r in imp]);yr=np.array([float(r['face_yaw_deg']) for r in imp])
bx=(np.floor(xr.min()/5)*5-1,np.ceil(xr.max()/5)*5+1)
by=(min(-10.,np.floor(yr.min()/10)*10),np.ceil(yr.max()/10)*10+2)
b.plot(bx,bx,ls='--',lw=1.1,color='#454f58',label='完全对准')
b.set_xlim(*bx);b.set_ylim(*by)
b.set_xlabel('指令的水平角（度）');b.set_ylabel('触拍时的水平角（度）')
b.set_title('拍面法向在水平面内的朝向',loc='left',size=12,weight='bold',pad=11,color=ink)
b.grid(color='#e1e8eb',linewidth=.6);b.set_axisbelow(True)
b.legend(frameon=False,loc='upper left',fontsize=8,ncol=2,handlelength=1.2,columnspacing=.85)
for ax in (a,b):
    for sp in ('bottom','left'):ax.spines[sp].set_color('#c6d2d7')
    ax.tick_params(length=0,pad=4,colors=muted)
fig.text(.035,.06,'左图每行重放同一组触拍。右图每个点代表一次触拍，虚线表示拍面方向与指令相同。',color=muted,fontsize=9.5)
fig.savefig(p/'ft48_18500_diagnosis.png',facecolor='white')
print(len(imp),counts,Counter(r['fault'] for r in imp),bx,by)
