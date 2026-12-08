"""Render same-camera A/B poses and official scored ball trajectories with software OpenGL."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.interpolate import CubicSpline
from analyze import read_npz

p = argparse.ArgumentParser(__doc__)
p.add_argument("root", type=Path)
p.add_argument("question", type=int)
args = p.parse_args()
root = args.root.resolve()
workspace = root.parent
os.environ.update(
    MUJOCO_GL="egl",
    PYOPENGL_PLATFORM="egl",
    EGL_PLATFORM="surfaceless",
    GALLIUM_DRIVER="llvmpipe",
    __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/50_mesa.json",
    LIBGL_ALWAYS_SOFTWARE="1",
    LP_NUM_THREADS="1",
)
sys.path.append(str(workspace / "expanded-flight-s17-RmrtLu/monitor-deps"))
sys.path.insert(0, str(workspace / "hope-25500-replays-gi8JKN"))
from render import Studio, camera, font
from shots import NAMES, a3, mujoco
from physics import flights
from shared import mesh
from PIL import Image, ImageDraw


def readcsv(name):
    with (root / "results" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


attempt = next(r for r in readcsv("by_attempt") if int(r["question"]) == args.question)
packets = [
    r for r in readcsv("opposite_packets") if int(r["question"]) == args.question
]
j = (int(attempt["attempt"]) - 1) % 48
start = (int(attempt["attempt"]) - 1) - j
anchor = float(attempt["anchor_ms"]) * 0.001
with np.load(workspace / "planner-first-sighting-oM79As/heldout_tracks.npz") as tracks:
    ix = np.flatnonzero(tracks["question"] == args.question).item()
    cam_points = tracks["tracks"][ix] + [0.58, 0.4225, 0.76]
cam_times = np.arange(len(cam_points)) / 300


def interpolate(t, times, points):
    return np.array([np.interp(t, times, v) for v in points.T])


class Shot:
    def __init__(self, arm):
        z = read_npz(root / arm / f"continuous-{start:03d}.npz")
        self.r = {k: v[j] for k, v in z.items()}
        r = self.r
        pose = np.c_[r["history_state"][:, :7], r["history_state"][:, 13:44]].astype(
            float
        )
        for k in range(1, len(pose)):
            if pose[k - 1, 3:7] @ pose[k, 3:7] < 0:
                pose[k, 3:7] *= -1
        self.spline = CubicSpline(anchor + (np.arange(66) - 60) * 0.02, pose)
        self.local = CubicSpline(anchor + np.arange(-5, 6) * 0.02, pose[-11:])
        self.touch = anchor + r["touch_time"] if r["touch"] else None
        self.end = anchor + 0.12
        self.status = "挥空"
        if self.touch is not None:
            f = flights(
                r["point"][None], r["out_velocity"][None], r["out_spin"][None], True
            )
            assert f["legal"][0] == r["legal"]
            np.testing.assert_allclose(f["landing"][0, :2], r["xy"])
            end = f["end_time"][0]
            keep = np.isfinite(f["free_flight_time"][0]) & (
                f["free_flight_time"][0] < end
            )
            self.times = self.touch + np.r_[f["free_flight_time"][0, keep], end]
            self.xyz = np.vstack((f["free_flight_path"][0, keep], f["end_xyz"][0]))
            self.status = {
                "net": "下网",
                "legal": "合法上台",
                "long": "出底线",
                "negative_y": "负 Y 侧出",
                "positive_y": "正 Y 侧出",
                "other": "未过网即落低",
            }[f["outcome"][0]]
            self.end = self.times[-1]

    def pose(self, t):
        q = (
            self.local(np.clip(t, anchor - 0.1, anchor + 0.1))
            if t >= anchor - 0.1
            else self.spline(t)
        )
        q[3:7] /= np.linalg.norm(q[3:7])
        return q

    def ball(self, t):
        if self.touch is not None and t >= self.touch:
            return interpolate(t, self.times, self.xyz)
        if t > self.end:
            return None
        if abs(t - anchor) <= 0.075:
            r = self.r
            age = t - anchor - r["offset"]
            return (
                r["center"]
                + age * r["vin"]
                + 0.5 * age**2 * mesh.acceleration(r["vin"], r["spin"])
            )
        return interpolate(t, cam_times, cam_points)


def panel(s, t, cam):
    q = s.pose(t)
    d = st.data
    d.qpos[:] = st.m.qpos0
    d.qpos[:7] = q[:7]
    d.qpos[st.qids] = q[7:]
    for slot in st.free:
        d.qpos[slot : slot + 3] = [50, 30, -20]
    mujoco.mj_forward(st.m, d)
    st.ren.update_scene(d, camera=cam, scene_option=st.opt)
    for name in ("mjRND_REFLECTION", "mjRND_SHADOW"):
        st.ren.scene.flags[getattr(mujoco.mjtRndFlag, name)] = 0
    for x in (0.58, 1.95, 3.32):
        height = 0.915 if x == 1.95 else 0.762
        st.line([x, -1.1025, height], [x, 0.4225, height], 0.005, [1, 1, 1, 1])
    for y in (-1.1025, 0.4225):
        st.line([0.58, y, 0.762], [3.32, y, 0.762], 0.004, [1, 1, 1, 1])
    ball = s.ball(t)
    if ball is not None and np.isfinite(ball).all():
        ts = np.linspace(max(0, t - 0.12), min(t, s.end), 24)
        pts = [s.ball(u) for u in ts]
        for i, (a, b) in enumerate(zip(pts, pts[1:])):
            if a is not None and b is not None and np.isfinite([a, b]).all():
                st.line(
                    a,
                    b,
                    0.004,
                    [1, 0.43, 0.12, 1]
                    if s.touch is not None and ts[i] >= s.touch
                    else [0.06, 0.87, 0.9, 1],
                )
        st.primitive(
            mujoco.mjtGeom.mjGEOM_SPHERE, [0.020] * 3, ball, [1, 0.87, 0.12, 1]
        )
    return Image.fromarray(st.ren.render()).resize((540, 298), Image.Resampling.LANCZOS)


a, b = Shot("A"), Shot("B")
out = root / "results" / f"q{args.question}_AB.mp4"
st = Studio()
close = camera([0.37, -0.24, 1.02], 2.54, -15, 118)
wide = camera([1.36, -0.22, 0.88], 4.6, -23, 114)


def txt(draw, xy, s, size, color="#183740"):
    draw.text(xy, s, font=font(size, False), fill=color, anchor="lt")


first_pending = next(
    int(r["receiver_and_actor_ms"]) for r in packets if r["decision"] == "pending"
)
confirm = int(attempt["first_confirm_ms"])
stops = {first_pending: "第一条异侧包暂存", confirm: "第二条确认，B 策略收到新目标"}
for arm, s in (("A", a), ("B", b)):
    if s.touch is not None:
        stops[round(s.touch * 1000)] = arm + " 首次触拍"
end = max(a.end, b.end, anchor + 0.1)
# One rendered frame per 10 ms simulation time, plus exact frames at key events.
times = sorted(
    {
        *range(max(0, first_pending - 140), round(end * 1000) + 16, 10),
        *stops,
        round(end * 1000),
    }
)
cmd = [
    "ffmpeg",
    "-y",
    "-loglevel",
    "error",
    "-f",
    "rawvideo",
    "-pix_fmt",
    "rgb24",
    "-s",
    "1120x484",
    "-r",
    "25",
    "-i",
    "pipe:0",
    "-an",
    "-threads",
    "1",
    "-c:v",
    "libx264",
    "-preset",
    "veryfast",
    "-crf",
    "18",
    "-pix_fmt",
    "yuv420p",
    "-movflags",
    "+faststart",
    str(out),
]
with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
    for ms in times:
        t = ms * 0.001
        im = Image.new("RGB", (1120, 484), "#f7f6f0")
        dr = ImageDraw.Draw(im)
        txt(dr, (13, 8), f"连续来球 {args.question}    ·    第 65,205 轮 EMA", 25)
        txt(dr, (695, 12), f"发球后 {ms} ms    ·    0.25 倍慢放", 20)
        for x, s, name in ((12, a, "A   原接收规则"), (566, b, "B   异侧两包确认")):
            txt(dr, (x, 52), name, 21)
            im.paste(panel(s, t, close if t <= anchor + 0.1 else wide), (x, 82))
            k = int(np.clip(np.floor((t - anchor) / 0.02 + 60 + 1e-7), 0, 65))
            public = s.r["public"][k]
            action = NAMES[int(public[10])] if public[10] else "未锁定"
            caption = (
                f"{action}  ·  目标高 {public[2] * 100:.1f} cm  ·  预计击球 {round((public[6] + anchor) * 1000)} ms"
                if public[9]
                else "等待首包"
            )
            txt(dr, (x, 395), caption, 16)
            if s.touch is not None and t + 0.0001 >= s.touch:
                txt(
                    dr,
                    (x, 426),
                    f"首触 {s.touch * 1000:.0f} ms"
                    + (f"   ·   {s.status}" if t + 0.001 >= s.end else ""),
                    18,
                    "#ad492b",
                )
            elif s.touch is None and t > anchor + 0.075:
                txt(dr, (x, 426), "挥空", 18, "#ad492b")
        txt(
            dr,
            (13, 461),
            stops.get(
                ms,
                "窗口末帧固定机器人，继续显示经评分器核对的球路。"
                if t > anchor + 0.1
                else "青色为来球，橙色为触拍后的球路。两侧使用同一机位和发球时钟。",
            ),
            15,
        )
        encoder.stdin.write(
            im.tobytes() * (12 if ms in stops or ms == times[-1] else 1)
        )
        if ms == confirm:
            im.save(root / "results" / f"q{args.question}_confirm.jpg")
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError("ffmpeg failed")
st.ren.close()
print(out, a.status, b.status)
