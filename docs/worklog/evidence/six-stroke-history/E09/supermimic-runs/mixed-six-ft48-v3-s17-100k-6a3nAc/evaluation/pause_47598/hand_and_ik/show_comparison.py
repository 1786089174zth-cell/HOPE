"""Compare two real policy rollouts to a bounded, double-verified backhand reference."""
import os, sys, subprocess
from pathlib import Path
os.environ.setdefault("MUJOCO_GL","egl")
import numpy as np
import mujoco
from PIL import Image,ImageDraw,ImageFont
pkg,base,out=map(Path,sys.argv[1:4])
sys.path[:0]=[str(pkg),str(base)]
import train
from supermimic_hope import a3
from replay_geometry import flight, NET, FAR, EDGE, HEIGHT, NET_TOP

W,H,CW,RH=1296,730,432,291
FPS=20
FON="/usr/share/fonts/opentype/noto/NotoSansCJK-"
def font(n,b=False):return ImageFont.truetype(FON+("Bold" if b else "Regular")+".ttc",n)
F28,F22,F20,F17,F15,F13=[font(*f) for f in [(28,True),(22,True),(20,True),(17,False),(15,False),(13,False)]]
ink="#143449";muted="#536e7c";basebg="#f4f7f7";green="#167658";red="#ac4b35"
model=mujoco.MjModel.from_xml_path(str(a3.GATE3_XML));model.vis.global_.offwidth=CW;model.vis.global_.offheight=RH;model.vis.quality.offsamples=2
for n in ("gate3_table_visual","gate3_table_collision","gate3_net_collision"):model.geom_pos[model.geom(n).id,:2]+=[.58,.4225]
model.geom_rgba[model.geom("gate3_table_visual").id]=[.09,.34,.47,1.]
model.geom_rgba[model.geom("gate3_net_collision").id]=[.81,.88,.90,.87]
data=mujoco.MjData(model);rend=mujoco.Renderer(model,height=RH,width=CW,max_geom=700)
cam=mujoco.MjvCamera();cam.lookat[:]=[.38,-.14,.91];cam.distance=2.70;cam.azimuth=111;cam.elevation=-13
opt=mujoco.MjvOption();opt.geomgroup[3]=0
jaddr=model.jnt_qposadr[[model.joint(n).id for n in a3.JOINTS]]
baddr=model.joint("gate3_ball_free_joint").qposadr[0]
def lerp(t,ts,vec):
    if t<=ts[0]:return vec[0]
    if t>=ts[-1]:return vec[-1]
    ix=np.searchsorted(ts,t)-1
    d=(t-ts[ix])/(ts[ix+1]-ts[ix]);return vec[ix]*(1.-d)+vec[ix+1]*d
def line(p,q,col):
    if np.linalg.norm(q-p)<.002:return
    scene=rend.scene;g=scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_CAPSULE,np.ones(3),np.zeros(3),np.eye(3).ravel(),np.array(col,np.float32))
    mujoco.mjv_connector(g,mujoco.mjtGeom.mjGEOM_CAPSULE,.005,p,q);scene.ngeom+=1
def dot(p):
    scene=rend.scene;g=scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_SPHERE,[.023]*3,p,np.eye(3).ravel(),np.array([1,.82,.05,1],np.float32));scene.ngeom+=1
def clip(z,row):
    i=np.flatnonzero((z["row"]==row)&(z["rep"]==0)).item()
    assert z["hit"][i]
    th=z["t_hit"][i]
    t,xyz,net,ok,reason=flight(z["point"][i],z["vout"][i],z["wout"][i],False)
    assert ok==z["legal"][i]
    target,vin,spin=(z[k][i] for k in ["target","vin","spin"])
    ta=np.linspace(-.075,th,20)
    acc=np.array([0.,0.,-9.81])-.12453915600992894*np.linalg.norm(vin)*vin+.00379260504480258*np.cross(spin,vin)
    inc=target+ta[:,None]*vin+.5*ta[:,None]**2*acc
    return dict(poses=z["pos"][i],tp=z["t_pose"],ta=ta,inc=inc,t=t+th,xyz=xyz,net=net,ok=ok,why=reason, th=th)
def paths(c,when):
    inc=c["inc"][c["ta"]<when]
    ide= c["ta"][0]<=when<=c["th"]
    if ide:inc=np.vstack([inc,lerp(when,c["ta"],c["inc"])])
    outp=c["xyz"][(c["t"]<when)&(np.arange(len(c["t"]))%4==0)]
    show=when>=c["ta"][0]
    ball=None
    if when>=c["th"]:
        ball=lerp(when,c["t"],c["xyz"])
        outp=np.vstack([outp,ball])
    elif ide:ball=inc[-1]
    return inc,outp,ball if show else None

def scene(c,t):
    pose=lerp(t,c["tp"],c["poses"]).copy();pose[3:7]/=np.linalg.norm(pose[3:7])
    data.qpos[:]=model.qpos0;data.qpos[:7]=pose[:7];data.qpos[jaddr]=pose[7:];data.qpos[baddr:baddr+3]=[0,0,-10]
    mujoco.mj_forward(model,data);rend.update_scene(data,camera=cam,scene_option=opt)
    inc,ret,ball=paths(c,t)
    for pts,col in [(inc,[.07,.82,.90,.96]),(ret,[1,.49,.12,.98])]:
        for p,q in zip(pts[:-1:2],pts[2::2]):line(p,q,col)
    if ball is not None:dot(ball)
    return Image.fromarray(rend.render()),inc,ret,ball
charts=["策略 · 原地正手","策略 · 跨步反手","IK 示范 · 跨步反手"]
explain=["题库给的指令","同一起始姿态，切换动作指令","按关节参考回放"]
reasons={"legal":"过网，合法落台","backward":"触拍，向后飞","short_of_net":"触拍，未飞到网","net_too_low":"触拍，网前高度不够","wide":"过网，出边线","long":"过网，出台","short_after_net":"回球太短","no_landing":"未落台"}
rows=[223363,132640,192614]
clps=[np.load(out/name) for name in ["motion_assigned.npz","motion_step_backhand.npz","ik_motion_step_backhand.npz"]]
source=[[clip(z,row) for z in clps] for row in rows]

def frame(index,now):
    selected=source[index];row=rows[index]
    width_min=min(-.32,min(c["xyz"][:,0].min()-.1 for c in selected))
    width_max=max(3.55,max(c["xyz"][:,0].max()+.13 for c in selected))
    top=max(1.67,max(c["xyz"][:,2].max()+.09 for c in selected))
    im=Image.new("RGB",(W,H),basebg);d=ImageDraw.Draw(im)
    d.rectangle((0,0,W,81),fill=ink)
    d.text((19,3),f"同一道 FT48 来球    /    {row}",font=F28,fill="white")
    d.text((21,48),f"第 47,598 轮   ·   配对起始姿态 1/16   ·   {index+1}/{len(rows)}",font=F17,fill="#c0d7df")
    d.text((W-282,27),f"相对题定击球时刻   {now:+.2f} s",font=F17,fill="white")
    for j,c in enumerate(selected):
        x=j*CW
        d.text((x+15,91),charts[j],font=F22,fill=ink)
        d.text((x+15,123),explain[j],font=F15,fill=muted)
        pic,inc,ret,ball=scene(c,now);im.paste(pic,(x,153))
        d.text((x+15,450),reasons[c["why"]],font=F20,fill=green if c["ok"] else red)
        l,tr,r,b=x+41,506,x+CW-20,634;zlo=.70
        def mp(X,Z):return l+(X-width_min)/(width_max-width_min)*(r-l), b-(Z-zlo)/(top-zlo)*(b-tr)
        for height in [.8,1.2,1.6]:
            if height>=top:continue
            y=mp(0,height)[1];d.line((l,y,r,y),fill="#d8e1e3");d.text((x+10,y-9),f"{height:.1f}",font=F13,fill=muted)
        d.text((x+12,480),"球心高度 / 米",font=F13,fill=muted)
        for xx,zz in [(EDGE,HEIGHT),(NET,NET_TOP),(FAR,HEIGHT)]:
            px,py=mp(xx,zz);d.line((px,b,px,py),fill="#587075",width=2)
        d.line((mp(EDGE,.76),mp(FAR,.76)),fill="#587075",width=2)
        for xx,tag in [(NET,"球网"),(FAR,"端线")]:
            px,py=mp(xx,zlo);d.text((px-12,b+1),tag,font=F13,fill=muted)
        if len(inc)>1:d.line([mp(z[0],z[2]) for z in inc],fill="#07889d",width=2)
        if len(ret)>1:d.line([mp(z[0],z[2]) for z in ret],fill=green if c["ok"] else red,width=3)
        if ball is not None:
            px,py=mp(ball[0],ball[2]);d.ellipse((px-4,py-4,px+4,py+4),fill="#edb927",outline=ink)
        if j:d.line((x,85,x,665),fill="#c0cdd1",width=2)
    d.rectangle((0,668,W,H),fill=ink)
    d.text((19,675),"上图为机器人关节回放，下图为同次触拍的侧视球路。青色为击球窗口内的来球。",font=F17,fill="white")
    d.text((19,704),"右栏显示重新求解的示范；中栏显示当前策略实际打出的球。球路画到首次降至台面高度。",font=F15,fill="#b9d0d8")
    return im
cmd=["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}","-r",str(FPS),"-i","-","-an","-c:v","libx264","-threads","3","-preset","veryfast","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(out/"forehand_backhand_ik.mp4")]
enc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
try:
    for ix,row in enumerate(rows):
        end=max(c["t"][-1] for c in source[ix])+.018
        dates=list(np.arange(-.32,.004,.020))+[.0]*5+list(np.arange(.02,end,.020))+[end]*11
        for t in dates:enc.stdin.write(frame(ix,t).tobytes())
        frame(ix,end).save(out/f"comparison_{row}.png")
finally:
    enc.stdin.close();code=enc.wait()
    rend.close()
if code:raise RuntimeError(f"ffmpeg returned {code}")
for z in clps:z.close()
