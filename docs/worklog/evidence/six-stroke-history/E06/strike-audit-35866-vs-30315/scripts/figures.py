"""Build Chinese audit figures from the raw run logs and per-ball evidence."""
import json,sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib import font_manager as fm
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

older, current, out = map(Path,sys.argv[1:])
# Matplotlib 3.5 cannot embed a TTC collection directly in a Type 42 PDF.
from tempfile import TemporaryDirectory
from fontTools.ttLib import TTFont
tmpfont = TemporaryDirectory()
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
cjk = str(Path(tmpfont.name)/'NotoAuditSC.ttf')
font=TTFont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',fontNumber=2)
chars={ord(c) for c in Path(__file__).read_text()} | set(range(32,127))
cmap={k:v for k,v in font.getBestCmap().items() if k in chars}
glyphs=['.notdef',*dict.fromkeys(cmap.values())]
glyphset=font.getGlyphSet()
outlines={}
for glyph in glyphs:
    pen=TTGlyphPen(None)
    glyphset[glyph].draw(Cu2QuPen(pen,.7,reverse_direction=True))
    outlines[glyph]=pen.glyph()
fb=FontBuilder(font['head'].unitsPerEm,isTTF=True)
fb.setupGlyphOrder(glyphs)
fb.setupCharacterMap(cmap)
fb.setupGlyf(outlines)
fb.setupHorizontalMetrics({g:font['hmtx'][g] for g in glyphs})
fb.setupHorizontalHeader(ascent=font['hhea'].ascent,descent=font['hhea'].descent)
fb.setupNameTable(dict(familyName='Noto Audit SC',styleName='Regular',psName='NotoAuditSC-Regular',fullName='Noto Audit SC Regular'))
fb.setupOS2(sTypoAscender=font['OS/2'].sTypoAscender,sTypoDescender=font['OS/2'].sTypoDescender,usWinAscent=font['OS/2'].usWinAscent,usWinDescent=font['OS/2'].usWinDescent)
fb.setupPost();fb.save(cjk)
fm.fontManager.addfont(cjk)
plt.rcParams.update({'font.family':fm.FontProperties(fname=cjk).get_name(),'font.size':10,
                    'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,
                    'axes.edgecolor':'#A8B4BD','axes.labelcolor':'#364D5D','text.color':'#1B3545',
                    'xtick.color':'#485B66','ytick.color':'#485B66','pdf.fonttype':42,'axes.axisbelow':True})
old_color,new_color='#146C78','#C14F31'
muted='#556D79'
palette={'ft48_interior':'#166C76','ft48_edge':'#954179','native_stream':'#BC6C21'}
source_names={'ft48_interior':'FT48 中部','ft48_edge':'FT48 边缘','native_stream':'连续预测'}
styles=['原地正手','原地反手','视频正手','跨步反手','右移重心正手','左移重心反手']
paper=PdfPages(out/'strike_diagnosis.pdf')
scaled_metrics={'hit':'hit_rate','position_pass':'position_pass_rate','pos_m':'strike_pos_err_m',
                'vel_mps':'strike_vel_err_mps','normal_deg':'strike_normal_err_deg'}
groups=[]
for label,run in [('四动作',older),('六动作',current)]:
    with (run/'metrics.jsonl').open() as f:
        logs=pd.DataFrame([json.loads(line) for line in f if line.strip()])
    logs=logs[logs.iteration>0].copy()
    logs['block']=(logs.iteration-1)//500
    for _,d in logs.groupby('block'):
        weight=d['task/strikes']
        row=dict(run=label,end=int(d.iteration.max()),strikes=int(weight.sum()),sampled_reward_per_s=d['collect/reward_per_s'].mean())
        for field,source in scaled_metrics.items():
            row[field]=np.average(d['task/'+source],weights=weight)
        for k in ('racket_position','racket_blade','racket_velocity','return_velocity','landing','causal_return'):
            row[k]=d['reward/'+k].mean() if 'reward/'+k in d else np.nan
        for name in palette:
            for stat in ('attempts','contacts','legal_returns'):
                if name+'/'+stat in d:row[name+'_'+stat]=round(d[name+'/'+stat].sum())
        groups.append(row)
hist=pd.DataFrame(groups)
hist.to_csv(out/'training_500iter.csv',index=False,float_format='%.8g')
labels=[('四动作','四动作参考训练',old_color),('六动作','六动作本次训练',new_color)]
def annotations(fig,title,subtitle,footer):
    fig.text(.065,.955,title,ha='left',va='top',size=20)
    fig.text(.065,.894,subtitle,ha='left',va='top',size=10,color=muted)
    fig.text(.065,.028,footer,ha='left',va='bottom',size=9,color=muted)
def prettify(ax,ylabel=None):
    ax.grid(axis='y',color='#d9e3e6',lw=.7)
    if ylabel:ax.set_ylabel(ylabel,labelpad=7)
def trainlines(ax,metric,scale=1):
    for key,name,col in labels:
        g=hist[hist.run==key];x=g.end/1000;y=g[metric]*scale
        ax.plot(x,y,label=name,c=col,lw=2.25)
        ax.scatter(x.iloc[-1],y.iloc[-1],s=20,color=col,zorder=4)
    ax.set_xlim(0,36);ax.set_xticks([0,5,10,15,20,25,30,35])
def finish(fig,file):
    fig.savefig(out/file,dpi=175,facecolor='white');paper.savefig(fig,facecolor='white');plt.close(fig)
def newgrid():
    fig,axs=plt.subplots(2,2,figsize=(12.6,8.8))
    fig.subplots_adjust(left=.09,right=.965,top=.775,bottom=.13,wspace=.25,hspace=.47)
    return fig,axs
fig,axs=newgrid()
annotations(fig,'两次长训从什么时候开始分化？','同一指标、各自训练题目。每点汇总最多 500 轮，击球指标按实际击球时刻样本数加权。','参考训练记录到 35,850 轮，本次记录到 30,300 轮。严格达标要求位置误差 <7.5 cm、速度误差 <0.5 m/s、拍面误差 <15°。')
for ax,(key,scale,title,unit) in zip(axs.flat,[('hit',100,'击球时刻严格达标率','%'),('pos_m',100,'拍心到目标的平均距离','cm'),('normal_deg',1,'拍面朝向的平均误差','度'),('sampled_reward_per_s',1,'采集时每秒平均总奖励','奖励 / 秒')]):
    trainlines(ax,key,scale);prettify(ax,unit);ax.set_title(title,loc='left',size=13,pad=6)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    if key=='pos_m':ax.axhline(7.5,color='#708593',ls=':',lw=1)
    if key=='normal_deg':ax.axhline(15.,color='#708593',ls=':',lw=1)
    if key=='hit':ax.set_ylim(-2,100)
for ax in axs[1]:ax.set_xlabel('训练迭代（千轮）')
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.96,.94),ncol=2,frameon=False)
finish(fig,'01_training.png')

old=np.load(out/'old_sample.npz')
new=np.load(out/'six_sample.npz')
samples=[('四动作',old,np.ones(len(old['row']),bool)),('六动作合计',new,np.ones(len(new['row']),bool)),
         ('六动作 FT48 静态',new,~new['stream']),('六动作连续',new,new['stream'])]
summ=[]
for label,z,mask in samples:
    for f in [0,*np.unique(z['style'])]:
        m=mask if f==0 else mask & (z['style']==f)
        summ.append(dict(group=label,style=int(f),n=int(m.sum()),teacher_present=int(np.sum(m & z['teacher'])),
                         arm_reference_on=int(np.sum(m & z['active'])),visible=int(np.sum(m & z['visible'])),
                         meets_nominal_lead=int(np.sum(m & (z['lead']>=z['minimum']-1e-5))),
                         median_first_visible_s=float(np.median(z['lead'][m & z['visible']]))))
pd.DataFrame(summ).to_csv(out/'supervision_by_style.csv',index=False)
fig=plt.figure(figsize=(12.6,8.8));gs=fig.add_gridspec(2,2,left=.09,right=.965,top=.78,bottom=.135,hspace=.51,wspace=.28,height_ratios=[1,1])
ax=fig.add_subplot(gs[0,0]);ax2=fig.add_subplot(gs[0,1]);ax3=fig.add_subplot(gs[1,:])
annotations(fig,'每道球有没有与目标相配的上身示范？','分别用各自原训练采样器抽取 49,152 题，在击球时刻检查上身模仿开关。连续组按站立基准姿态锁定动作。','静态 FT48 训练样本的预告全部短于对应模板配置。模板提前量是代码参数，机器人的实际最短准备时间需另测。')
x=np.arange(len(samples));zero=np.zeros(len(x))
for key,title,col in [('on','有上身示范',old_color),('off','已见目标、无上身示范','#B7C8CE'),('idle','未见有效目标','#EBC69B')]:
    vals=[]
    for name,z,m in samples:
        flags={'on':z['active'],'off':z['visible']&~z['active'],'idle':~z['visible']}
        vals.append(100*np.mean(flags[key][m]))
    ax.bar(x,vals,.65,bottom=zero,color=col,label=title)
    if key=='on':
        for i,val in enumerate(vals):ax.text(i,val/2,f'{val:.1f}%',ha='center',va='center',size=9,color='white')
    zero+=vals
ax.set_xticks(x,['四动作','六动作合计','六动作静态','六动作连续']);ax.set_ylim(0,111);ax.set_title('训练时真正开启上身模仿的比例',loc='left',size=13);prettify(ax,'%');ax.legend(fontsize=8,loc='upper left',bbox_to_anchor=(-.02,1.3),ncol=3,frameon=False)
for name,z,m,col in [('四动作',old,samples[0][2],old_color),('六动作静态',new,~new['stream'],new_color),('六动作连续',new,new['stream'],'#A78619')]:
    a=np.sort(z['lead'][m & z['visible']]);ax2.plot(a,100*np.arange(1,len(a)+1)/len(a),label=name,color=col,lw=2)
ax2.set_xlim(0,1.22);ax2.set_ylim(0,103);ax2.set_xlabel('首个可见目标距击球的时间（秒）')
ax2.set_title('首包提前量分布',loc='left',size=13);prettify(ax2,'累计比例（%）');ax2.legend(frameon=False,loc='lower right',fontsize=8)
f=np.arange(1,7)
for j,(is_stream,col,name) in enumerate([(False,'#4B8592','静态 FT48'),(True,new_color,'连续预测')]):
    vals=[100*np.mean(new['active'][(new['style']==k)&(new['stream']==is_stream)]) for k in f]
    bars=ax3.bar(f+(-.17 if not j else .17),vals,.32,color=col,label=name)
    ax3.bar_label(bars,fmt='%.1f',padding=2,fontsize=9)
ax3.set_xticks(f,styles);ax3.set_ylim(0,40);ax3.set_title('六个动作各自得到上身示范的比例',loc='left',size=13);prettify(ax3,'%');ax3.legend(frameon=False,ncol=2,loc='upper left')
finish(fig,'02_supervision.png')

paired=pd.read_csv(out/'paired_checkpoint_balls.csv')
paired['suite']='留出'
fre=(out/'fresh_checkpoint_balls.csv')
if fre.exists():
    nd=pd.read_csv(fre);nd['suite']='全新来球';paired=pd.concat([paired,nd],ignore_index=True)
totals=paired.groupby(['suite','mode','model']).agg(n=('row','size'),hits=('contact','sum'),legal=('legal','sum'),median_error_m=('error_m','median')).reset_index()
totals.to_csv(out/'checkpoint_summary.csv',index=False,float_format='%.8g')
fig,axs=newgrid()
annotations(fig,'实际碰到了多少球？','上排来自六动作训练逐球计数。下排冻结权重，以相同初始状态和相同来球对照两个策略，每组 192 球。','训练用扫掠拍面统计，闭环对照用 MuJoCo 球拍碰撞网格复核。准确目标提前 0.8 秒给出，仅用于诊断。留出题按六动作模型划分，全新来球独立生成。')
for ax,idx,title in zip(axs[0],('contacts','legal_returns'),('六动作训练中的触拍率','六动作训练中的合法回球率')):
    g=hist[hist.run=='六动作']
    for name,col in palette.items():
        y=100*g[name+'_'+idx]/g[name+'_attempts']
        ax.plot(g.end/1000,y,c=col,label=source_names[name],lw=2)
    ax.set_title(title,loc='left',size=13);prettify(ax,'%');ax.set_xlabel('训练迭代（千轮）');ax.set_ylim(-.24,14 if idx=="contacts" else 8.4)
axs[0,0].legend(frameon=False,fontsize=8,ncol=3,loc='upper left')
modes=[('留出','native_stream','留出题\n连续预测'),('留出','truth_800ms','留出题\n提前给准确信息')]
if fre.exists():modes.extend([('全新来球','native_stream','全新来球\n连续预测'),('全新来球','truth_800ms','全新来球\n提前给准确信息')])
for ax,metric,title in zip(axs[1],['hits','legal'],['闭环对照中的触拍数','闭环对照中的合法回球数']):
    xx=np.arange(len(modes))
    for model,j,col in [(35866,-.18,old_color),(30315,.18,new_color)]:
        vals=[int(totals[(totals.suite==suite)&(totals['mode']==mode)&(totals.model==model)][metric].iloc[0]) for suite,mode,_ in modes]
        bars=ax.bar(xx+j,vals,.33,color=col,label=f'{model:,} 轮')
        ax.bar_label(bars,padding=2,fontsize=9)
    ax.set_ylim(0,192);ax.set_yticks([0,48,96,144,192]);ax.set_xticks(xx,[s[2] for s in modes],fontsize=9)
    ax.set_title(title,loc='left',size=13);prettify(ax,'球 / 192')
axs[1,0].legend(frameon=False,ncol=2,loc='upper left',fontsize=8)
finish(fig,'03_physical_contacts.png')

shifts=pd.read_csv(out/'shifted_teacher_rewards.csv')
fig,axs=newgrid()
annotations(fig,'为什么落点奖励上升，机器人仍在空挥？','上排对照原始训练奖励项。下排固定挥拍速度和姿态，把同一条示范横移 20 cm，重新调用当前训练奖励。','横移实验为六动作各 32 条，共 192 条静态题示范。奖励取击球帧，对每组取中位数；触拍和合法回球取整个击球窗口。')
for ax,metric,title in zip(axs[0],['racket_position','landing'],['训练中的拍心位置奖励','训练中的假设落点奖励（landing）']):
    trainlines(ax,metric);prettify(ax,'奖励项均值');ax.set_xlabel('训练迭代（千轮）');ax.set_title(title,loc='left',size=13)
axs[0,0].legend(fontsize=9,frameon=False)
ax,ax2=axs[1];exps=list(shifts.groupby('shift_y_m',sort=True));xx=np.arange(3)
for j,((delta,g),col) in enumerate(zip(exps,[old_color,new_color])):
    bars=ax.bar(xx+(-.18 if j==0 else .18),[g[k].median() for k in ['racket_position','racket_velocity','landing']],.33,color=col,label=('原示范' if j==0 else '横移 20 cm'))
    ax.bar_label(bars,fmt='%.2f',fontsize=9,padding=1)
ax.set_xticks(xx,['拍心位置','拍速','假设落点']);ax.set_ylim(0,2.6);prettify(ax,'奖励值');ax.set_title('同一挥拍的三个奖励分量',loc='left',size=13);ax.legend(frameon=False,ncol=2,fontsize=9)
for j,((delta,g),col) in enumerate(zip(exps,[old_color,new_color])):
    bars=ax2.bar(np.arange(2)+(-.18 if j==0 else .18),[g.contact.sum(),g.legal.sum()],.33,color=col)
    ax2.bar_label(bars,padding=2)
ax2.set_ylim(0,216);ax2.set_yticks([0,48,96,144,192]);ax2.set_xticks([0,1],['触拍','合法回球']);prettify(ax2,'球 / 192');ax2.set_title('同一挥拍的物理结果',loc='left',size=13)
finish(fig,'04_reward_test.png')
if fre.exists() and 'lock_code' in new.files:
    native=nd[(nd['mode']=='native_stream') & (nd.model==30315)]
    datasets=[('训练采样中的连续题',new['style'][new['stream']],new['lock_code'][new['stream']],new['final_y_code'][new['stream']]),
              ('全新生成的来球',native['style'].to_numpy(),native['locked_code'].to_numpy(),native['final_y_code'].to_numpy())]
    fig,axes=plt.subplots(1,2,figsize=(12.6,8.8))
    fig.subplots_adjust(left=.105,right=.965,top=.76,bottom=.25,wspace=.32)
    annotations(fig,'锁对了正反手，是否就选对了具体动作？','横轴是锁定的动作，纵轴是按真实击球点匹配的动作。格中数字为同一行内的百分比。','训练图使用原采样器和站立基准姿态。新来球图使用同一次闭环对照中实际发出的动作编号。')
    short=['原地正','原地反','视频正','跨步反','右移正','左移反']
    stats=[]
    for ax,(title,truth,locked,last_y) in zip(axes,datasets):
        live=locked>0
        tru,code=truth[live],locked[live]
        cm=np.zeros((6,6),int)
        np.add.at(cm,(tru-1,code-1),1)
        pct=100*cm/cm.sum(1)[:,None]
        ax.imshow(pct,vmin=0,vmax=100,cmap='Blues')
        for i in range(6):
            for j in range(6):
                ax.text(j,i,f'{pct[i,j]:.0f}',ha='center',va='center',size=9,color='white' if pct[i,j]>=55 else '#20384A')
        exact=(code==tru).sum();side=(code%2==tru%2).sum()
        ax.set_xticks(range(6),short,rotation=30,ha='right');ax.set_yticks(range(6),short)
        ax.set_xlabel('锁定动作');ax.set_ylabel('真实击球点对应动作')
        ax.set_title(f'{title}（锁定 {len(tru):,} / {len(truth):,}）',loc='left',size=12,pad=13)
        ax.text(.5,-.25,f'正反手正确 {100*side/len(tru):.1f}%     具体动作正确 {100*exact/len(tru):.1f}%',transform=ax.transAxes,ha='center',fontsize=10)
        stats.append(dict(group=title,draws=len(truth),locked=len(tru),correct_side=side,correct_style=exact,
                          same_hand_wrong_style=int(side-exact),wrong_hand=int(len(tru)-side),final_y_matches=int(np.sum(last_y[live]==tru))))
    pd.DataFrame(stats).to_csv(out/'locked_action_summary.csv',index=False)
    finish(fig,'05_action_lock.png')
paper.close()
