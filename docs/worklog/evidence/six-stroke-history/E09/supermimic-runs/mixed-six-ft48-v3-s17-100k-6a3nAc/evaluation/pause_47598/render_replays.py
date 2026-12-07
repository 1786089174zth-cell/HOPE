"""Render the recorded robot joint states with MuJoCo and a synchronized overhead ball track."""
import argparse,os,sys,subprocess
from pathlib import Path
os.environ.setdefault('MUJOCO_GL','egl')
import mujoco,numpy as np
from PIL import Image,ImageDraw,ImageFont
from replay_geometry import *
ap=argparse.ArgumentParser()
ap.add_argument('pkg',type=Path);ap.add_argument('series',choices=['ft48','heldout']);ap.add_argument('--preview',action='store_true')
args=ap.parse_args();sys.path.insert(0,str(args.pkg));from supermimic_hope import a3
dest=Path(__file__).resolve().parent
files=sorted((dest/'clips').glob(args.series+'_*.npz'))
W,H=1152,528;VW,VH=684,384;fps=24
fontbase='/usr/share/fonts/opentype/noto/NotoSansCJK-'
def font(n,bold=False):return ImageFont.truetype(fontbase+('Bold' if bold else 'Regular')+'.ttc',n)
f26,f21,f17,f15,f13=font(26,True),font(21,True),font(17),font(15),font(13)
navy='#132837';paper='#f6f8f8';ink='#213e4b';muted='#526d79';cyan='#17899e';gold='#b35408';pink='#b22f69';green='#18765e'
names=['原地正手','原地反手','视频正手','跨步反手','右移重心正手（平滑版）','左移重心反手']
reason={'legal':'合法落台','no_packet':'无首包，未触拍','outside_blade':'挥空 · 球从拍边外经过','short_of_net':'回球太短 · 未到网','wide':'出对方边线'}
m=mujoco.MjModel.from_xml_path(str(a3.GATE3_XML))
m.vis.global_.offwidth=VW;m.vis.global_.offheight=VH;m.vis.quality.offsamples=2
for g in ('gate3_table_visual','gate3_table_collision','gate3_net_collision'):
    m.geom_pos[m.geom(g).id,:2]+=[.58,.4225]
m.geom_rgba[m.geom('gate3_table_visual').id]=[.09,.35,.51,1.]
m.geom_rgba[m.geom('gate3_net_collision').id]=[.78,.86,.9,.85]
d=mujoco.MjData(m);ren=mujoco.Renderer(m,height=VH,width=VW,max_geom=3000)
cam=mujoco.MjvCamera();cam.lookat[:]=[.48,-.14,.86];cam.distance=2.92;cam.azimuth=111;cam.elevation=-13
opt=mujoco.MjvOption();opt.geomgroup[3]=0
jaddr=m.jnt_qposadr[[m.joint(n).id for n in a3.JOINTS]]
baddr=m.joint('gate3_ball_free_joint').qposadr[0]
def line3(p,q,col,width=.005):
    if np.linalg.norm(np.asarray(q)-p)<.001:return
    scene=ren.scene;g=scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_CAPSULE,np.ones(3),np.zeros(3),np.eye(3).ravel(),np.array(col,np.float32))
    mujoco.mjv_connector(g,mujoco.mjtGeom.mjGEOM_CAPSULE,width,p,q);scene.ngeom+=1
def sphere(p,col):
    scene=ren.scene;g=scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_SPHERE,[.025,.025,.025],p,np.eye(3).ravel(),np.array(col,np.float32));scene.ngeom+=1
def sample(t,ts,x):
    k=np.clip(np.searchsorted(ts,t,side='right')-1,0,len(ts)-1)
    if k==len(ts)-1 or t<=ts[0]:return x[k].copy()
    u=(t-ts[k])/(ts[k+1]-ts[k]);return (1-u)*x[k]+u*x[k+1]
def arrow(dc,p,q,fill):
    p=np.array(p);q=np.array(q);axis=q-p
    if np.linalg.norm(axis)<2:return
    unit=axis/np.linalg.norm(axis);tangent=np.array([-unit[1],unit[0]])
    dc.line((tuple(p),tuple(q)),fill=fill,width=3)
    dc.polygon([tuple(q),tuple(q-9*unit+4*tangent),tuple(q-9*unit-4*tangent)],fill=fill)
def drawframe(data,t,ii,is_pause):
    shot=data['row'].item();family=int(data['family']);fault=str(data['fault']);hit=bool(data['contact']);th=float(data['th'])
    tb,ball,tp,poses=(data[k] for k in ('tb','ball','tp','poses'))
    show=t>=tb[0];when=np.clip(t,tb[0],tb[-1]);pos=sample(when,tb,ball)
    pose=sample(t,tp,poses);pose[3:7]/=np.linalg.norm(pose[3:7])
    d.qpos[:]=m.qpos0;d.qpos[:7]=pose[:7];d.qpos[jaddr]=pose[7:];d.qpos[baddr:baddr+3]=[80,0,-13]
    mujoco.mj_forward(m,d);ren.update_scene(d,camera=cam,scene_option=opt)
    ren.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=0;ren.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION]=0
    # Table edge and net tape match the station-relative scorer.
    for y in (CENTER_Y-HALFW,CENTER_Y+HALFW):
        line3([EDGE,y,.761],[FAR,y,.761],[.88,.94,.97,1.],.002)
    for xx in (EDGE,FAR):
        line3([xx,CENTER_Y-HALFW,.761],[xx,CENTER_Y+HALFW,.761],[.88,.94,.97,1.],.002)
    line3([NET,CENTER_Y-HALFW,.913],[NET,CENTER_Y+HALFW,.913],[.9,.95,.99,1.],.003)
    pre=np.flatnonzero(tb<min(when,th+1e-9)) if hit else np.flatnonzero(tb<when)
    post=np.flatnonzero((tb>=th)&(tb<when)) if hit else np.array([],int)
    def segment(indices,current,pos_stop):
        if not len(indices):return []
        idx=np.unique(np.r_[indices[::max(1,len(indices)//50)],indices[-1]])
        arr=list(ball[idx])
        if current:arr.append(pos_stop)
        return arr
    incoming=segment(pre,(not hit or when<=th),pos)
    outgoing=segment(post,hit and when>th,pos)
    if hit and when>=th:
        impact=sample(th,tb,ball)
        if incoming:incoming.append(impact)
        if not outgoing:outgoing=[impact]
    for path,col in [(incoming,[.05,.81,.93,.9]),(outgoing,[1,.55,.12,.94])]:
        for p0,p1 in zip(path[:-1],path[1:]):line3(p0,p1,col,.005)
    if show:sphere(pos,[1,.91,.22,1.])
    scene=Image.fromarray(ren.render());im=Image.new('RGB',(W,H),paper);im.paste(scene,(0,69))
    dc=ImageDraw.Draw(im);dc.rectangle((0,0,W,68),fill=navy);dc.rectangle((0,454,W,H),fill=navy)
    title='FT48 固定目标正手' if args.series=='ft48' else '连续 Planner · 留出球'
    dc.text((18,4),f'{title}   /   '+('正手来球（未锁手）' if fault=='no_packet' else names[family]),font=f26,fill='white')
    dc.text((19,41),f'第 47,598 轮   ·   仿真回放   ·   题库行 {shot}   ·   {ii+1} / {len(files)}',font=f15,fill='#bdcfd8')
    dc.text((718,15),reason[fault],font=f26,fill=('#86e6b3' if fault=='legal' else '#ffc293'))
    dc.text((706,76),'俯视球路',font=f21,fill=ink)
    dc.text((706,108),'青色为来球，橙色为触拍后的回球',font=f15,fill=muted)
    # Isotropic world-to-screen projection, computed once per shot including wide balls.
    xmin,xmax=min(-.16,float(ball[:,0].min())-.13),max(3.51,float(ball[:,0].max())+.12)
    ymin,ymax=min(-1.27,float(ball[:,1].min())-.12),max(.64,float(ball[:,1].max())+.12)
    left,top,ww,hh=707,147,426,211
    scale=min(ww/(xmax-xmin),hh/(ymax-ymin))
    def mp(p):return (left+.5*(ww-scale*(xmax-xmin))+(float(p[0])-xmin)*scale,
                      top+.5*(hh-scale*(ymax-ymin))+(ymax-float(p[1]))*scale)
    dc.rectangle((mp([EDGE,CENTER_Y+HALFW]),mp([FAR,CENTER_Y-HALFW])),fill='#dcebe9',outline='#739798',width=2)
    dc.line([mp([EDGE,CENTER_Y]),mp([FAR,CENTER_Y])],fill='#ffffff',width=1)
    dc.line([mp([NET,CENTER_Y+HALFW]),mp([NET,CENTER_Y-HALFW])],fill='#52696e',width=3)
    for xx,lab in ((EDGE+.65,'本方'),(NET+.65,'对方')):
        px,py=mp([xx,CENTER_Y]);dc.text((px-15,py-10),lab,font=f15,fill='#89a39f')
    for path,col in [(incoming,cyan),(outgoing,gold)]:
        if len(path)>1:dc.line([mp(pt) for pt in path],fill=col,width=3)
    if show:
        x,y=mp(pos);dc.ellipse((x-5,y-5,x+5,y+5),fill='#f4b51c',outline='#5b4718',width=1)
    if hit and th<=t:
        pos0=sample(th,tb,ball);xx,yy=mp(pos0);dc.ellipse((xx-3,yy-3,xx+3,yy+3),fill=ink)
        if args.series=='ft48':
            for k,col in [('want',green),('normal',pink)]:arrow(dc,mp(pos0),mp(pos0+.47*data[k]),col)
    if args.series=='ft48':
        dc.text((706,377),'紫箭头为实测拍面法向，绿箭头为指令方向',font=f15,fill=muted)
        dc.text((706,409),str(data['extra']).replace('球心到拍心','穿过拍面时偏心'),font=f17,fill=ink)
        footer='固定题只在击球窗口显示来球。回球画到首次降至台面高度。'
    else:
        lead=float(data['lead'])
        tag=('此球未收到首包' if not np.isfinite(lead) else f'首包提前 {lead:.2f} 秒'+('  ·  目标已可见' if t>=-lead else '  ·  等待首包'))
        dc.text((706,381),tag,font=f17,fill=ink)
        dc.text((706,412),'球路按评估题的发球初态重建',font=f15,fill=muted)
        footer='每段是一道独立来球。球路与触拍由同一轮仿真复现。'
    tag='触拍定格' if is_pause and hit else '过击球平面' if is_pause else '慢放 0.4×'
    dc.text((18,462),f'{tag}     {t-th:+.2f} 秒',font=f21,fill='white')
    dc.text((19,495),footer,font=f15,fill='#d0dde1')
    return im
name='forehand_failures' if args.series=='ft48' else 'robot_returns'
if args.preview:
    with np.load(files[1]) as data:drawframe(data,float(data['th'])+.001,1,True).save(dest/(name+'_preview.jpg'))
else:
    command=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(fps),'-i','-','-an','-c:v','libx264','-threads','4','-preset','veryfast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(dest/(name+'.mp4'))]
    proc=subprocess.Popen(command,stdin=subprocess.PIPE)
    try:
        frames=0
        for i,path in enumerate(files):
            with np.load(path) as src:data={k:src[k] for k in src.files}
            th=float(data['th']);tb=data['tb'];tp=data['tp']
            start=max(tp[0],max(-.46,tb[0]-.38) if args.series=='ft48' else max(-1.13,tb[0]-.12))
            end=max(tb[-1],th+.12)
            before=np.arange(start,th,.4/fps)
            after=np.arange(th+.4/fps,end,.4/fps)
            for t in before:
                proc.stdin.write(drawframe(data,t,i,False).tobytes())
            impact=drawframe(data,th+.00001,i,True)
            if i==1:impact.save(dest/(name+'_preview.jpg'))
            for _ in range(12):proc.stdin.write(impact.tobytes())
            for t in after:proc.stdin.write(drawframe(data,t,i,False).tobytes())
            last=drawframe(data,end,i,False)
            for _ in range(10):proc.stdin.write(last.tobytes())
            frames+=len(before)+len(after)+22
        proc.stdin.close();assert proc.wait()==0
        print(name,frames,'frames',len(files),'shots',flush=True)
    finally:
        if proc.poll() is None:proc.kill()
ren.close()
