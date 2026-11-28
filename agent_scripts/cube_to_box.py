"""Agent script: put the cube in the box using only harness.py.

Each phase checks proprioception (gripper opening) and stops with a clear
message if something went wrong, so the next script can repair from there.
Prints the camera image paths after every phase for visual checks.
"""
import json, math, sys
from harness import move, objects

HOLD_Z = 0.065        # carry height: highest reachable with a straight-down tool
GRASP_Z = 0.016       # TCP height for grasping a ~3 cm cube near mid-height


def find(suffix, looks=3):
    """objects() is noisy (a few mm, sometimes misses): average a few detections."""
    hits = [o for _ in range(looks) for o in objects() if o["name"].endswith(suffix)]
    if not hits:
        raise SystemExit(f"STOP: no object ending in {suffix!r} detected in {looks} looks")
    best = dict(hits[0])
    for k in ("centroid", "size"):
        best[k] = [sum(h[k][i] for h in hits) / len(hits) for i in range(3)]
    return best


def heading_deg(x, y):
    return math.degrees(math.atan2(y, x))


def grasp_pose(cube):
    """TCP at the cube centre (AGENT.md), jaws aligned with the cube's faces."""
    cx, cy, _ = cube["centroid"]
    roll = cube["yaw_deg"] - heading_deg(cx, cy)
    roll = (roll + 45) % 90 - 45  # any face normal works; pick the smallest roll
    return cx, cy, roll


def place_pose(box, roll, cube_half):
    """The held cube sits near the TCP, so put the TCP over the box centre."""
    bx, by, _ = box["centroid"]
    return bx, by


def stop(msg, r):
    print("STOP:", msg, json.dumps(r["gripper"]), r["images"])
    sys.exit(1)


cube, box = find("cube"), find("box")
print("cube", cube["name"], cube["centroid"], "yaw", cube["yaw_deg"], "| box", box["name"], box["centroid"])
x, y, roll = grasp_pose(cube)
print(f"grasp tcp ({x:.4f}, {y:.4f}) roll {roll:.1f}")

r = move([{"pos": [x, y, 0.06], "pitch": 90, "roll": roll, "gripper": "open", "duration": 2.5},
          {"pos": [x, y, GRASP_Z], "pitch": 90, "roll": roll, "duration": 2.0}])
print("phase approach ->", r["images"]["wrist"])
r = move([{"pos": [x, y, GRASP_Z], "pitch": 90, "roll": roll, "gripper": "closed", "duration": 1.5}])
print("phase close ->", r["gripper"], r["images"]["wrist"])
if r["gripper"]["opening"] < 0.05:
    stop("gripper closed on nothing", r)

r = move([{"pos": [x, y, HOLD_Z], "pitch": 90, "roll": roll, "duration": 2.0}])
print("phase lift ->", r["gripper"], r["images"]["wrist"])
if r["gripper"]["opening"] < 0.05:
    stop("cube slipped out during lift", r)

px, py = place_pose(box, roll, cube["size"][0] / 2)
r = move([{"pos": [px, py, HOLD_Z], "pitch": 90, "roll": roll, "duration": 3.0}])
print(f"phase carry -> tcp ({px:.4f}, {py:.4f})", r["gripper"], r["images"]["wrist"])
if r["gripper"]["opening"] < 0.05:
    stop("cube lost during carry", r)

r = move([{"pos": [px, py, HOLD_Z], "pitch": 90, "roll": roll, "gripper": "open", "duration": 1.0}])
print("phase release ->", r["gripper"], r["images"]["wrist"])
r = move([{"pos": [0.20, 0.0, 0.15], "pitch": 40, "roll": 0, "duration": 2.5}])
print("phase retreat ->", r["images"]["top"])
for o in objects():
    print("after:", o["name"], o["centroid"], "top_z", o["top_z"])
