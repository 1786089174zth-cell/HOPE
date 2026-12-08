"""Publish the saved noisy stream once to two isolated packetizers on the same clock."""

import argparse
import csv, time, json
from pathlib import Path
import rclpy
from geometry_msgs.msg import PoseArray, Pose
from rclpy.qos import qos_profile_sensor_data

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("frames", type=Path)
parser.add_argument("clock", type=Path)
args = parser.parse_args()
rclpy.init()
node = rclpy.create_node("s17_camera_replay")
pub = node.create_publisher(PoseArray, "/poses/planner_full", qos_profile_sensor_data)
wait = time.monotonic() + 12
while pub.get_subscription_count() < 2 and time.monotonic() < wait:
    rclpy.spin_once(node, timeout_sec=0.05)
assert pub.get_subscription_count() == 2, pub.get_subscription_count()
with args.frames.open() as f:
    rows = list(csv.DictReader(f))
wall = time.time_ns() + 250000000
args.clock.write_text(json.dumps(dict(wall_start_ns=wall)))
for row in rows:
    t = round(float(row["time"]) * 1e9) + wall
    dt = (t - time.time_ns()) / 1e9
    if dt > 0:
        time.sleep(dt)
    if row["seen"] == "0":
        continue
    m = PoseArray()
    m.header.stamp.sec, m.header.stamp.nanosec = divmod(t, 10**9)
    m.header.frame_id = "world"
    p = Pose()
    p.position.x, p.position.y, p.position.z = [
        float(row["camera_" + axis]) for axis in "xyz"
    ]
    p.orientation.w = 1.0
    m.poses = [p]
    pub.publish(m)
time.sleep(0.4)
node.destroy_node()
rclpy.shutdown()
