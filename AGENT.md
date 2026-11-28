# AGENT.md: controlling the SO-101 arm

You control a real-robot-style arm (currently simulated) by writing short Python
scripts against `harness.py`. The robot server keeps running between scripts,
so the arm stays where you left it.

```python
from harness import observe, objects, move, reset, MoveRefused
```

There are no `pick()` or `place()` helpers. You write the grasp logic yourself
from the primitives below.

## Rules
1. **Look after every move.** `move()` and `observe()` return image file paths
   (`result["images"]["top"]`, `["wrist"]`). Open them and check what actually
   happened. Don't assume a grasp worked. (If the server runs in text-feedback
   mode, `move()` returns `result["summary"]` instead; read it, and call
   `observe()` when you need to see.)
2. Use only `harness.py`. Never import MuJoCo or read simulator state.
3. If a move is refused, nothing moved. Read `e.code` and the message and fix the request.
4. Watch `result["events"]` and `result["budget"]`. Every call costs one step.

## Frame and units
- Origin: centre of the robot base, on the table surface. The table top is z = 0.
- +x points straight ahead of the robot, +y to the robot's left, +z up.
- Positions in **metres**. Angles in the API in **degrees**.
- Top camera image: robot base at the bottom, +x toward the top of the image,
  +y toward the **left** of the image.

## API

| call | returns |
|---|---|
| `observe()` | `images` {top, wrist} (PNG paths), `joints_deg`, `tcp` {pos, pitch, roll}, `gripper` {opening, commanded}, `sim_time` |
| `objects()` | list of `{id, name, centroid [x,y,z], size [dx,dy,dz], yaw_deg, top_z, pixel_center, pixels}` seen by the top camera. Objects hidden by the arm are missing. **Noisy** like a real detector: ~3 mm position error, ~2 mm size error, ~2° yaw error, and about 1 call in 20 misses an object. Call again if something is missing or looks off. |
| `move(waypoints)` | runs the whole trajectory and returns state + `code`, `events`, images (or `summary`), or raises `MoveRefused` |
| `reset(seed)` | new episode: arm to home, objects placed at random |

A **waypoint** is where the tool should be at the end of a segment:

```python
{"pos": [x, y, z],      # TCP position, metres
 "pitch": 90,           # tool axis angle below horizontal, deg (90 = straight down, 0 = straight out)
 "roll": 0,             # wrist roll, deg (range about -155..+160)
 "gripper": "open",     # "open" | "closed" | 0..1 (fraction open), optional (keeps current)
 "duration": 1.5}       # seconds for this segment
```

The server moves the TCP in a **straight line** from the current pose through each
waypoint, interpolating pitch, roll and gripper linearly. Before anything moves,
it checks every point along the path for workspace bounds, reachability, joint
limits and joint speed (max 2 rad/s).

### Refusals (`MoveRefused`; nothing moved)
`e.code` is one of `invalid_request`, `workspace`, `unreachable`, `joint_limit`,
`too_fast`, `budget_exhausted`, `motion_disabled` (real arm in read-only mode: stop and
tell the operator). `e.details` has the waypoint index and numbers
(e.g. `min_duration_s` for `too_fast`).

### Events (the move ran; something went wrong)
Detected only from servo positions, as on the real arm:
- `blocked`: an arm joint ended more than 5° from its target (hit something).
- `grasp_missed`: the gripper closed during this move and nothing is between the fingers.
- `grasp_lost`: you were holding something at the start of the move and the fingers are now empty.

`result["code"]` is `"ok"` or the first event. No event does not prove success: still look.

### Budget
Every response carries `budget`: `steps_left` (API calls), `sim_time_left_s`
(seconds of arm motion) and `wall_time_left_s`. When any runs out, moves are
refused with `budget_exhausted`. Plan to finish with margin.

## The arm's limits (important)
- **5 joints plus the gripper.** You choose position, pitch and roll. The heading of
  the tool always points away from the base (it follows the base rotation).
- **Reach depends on pitch:**
  - pitch 90 (straight down): TCP z only up to about **0.07 m**, at a horizontal
    distance of about 0.06–0.27 m from the base.
  - pitch 45–60: works from the table up to about 0.15–0.20 m high, out to about 0.35 m.
  - To travel high, use a smaller pitch. Switch to steep pitches only near the table.
- Workspace bounds: x [-0.05, 0.45], y [-0.35, 0.35], z [0.005, 0.40].
- The reported `tcp.pitch` can read a little above 90 if the tool got pushed past
  vertical (tipped back toward the base), e.g. after a `blocked` move. Moves from
  there work normally; requested pitches stay within [-90, 90].

## The gripper (read this before grasping)
- **The TCP is about 20 mm in front of the fixed fingertip**, roughly where the centre
  of a 3–4 cm object ends up between the fingers. The fingertips are level with the TCP.
- The **moving finger** swings toward the fixed one. Fully open, its tip is about
  100 mm away and raised. Closed on nothing, the gap is about 3 mm.
- Pointing straight down at roll 0, the fixed finger is on the side **toward the base**
  and the moving finger on the side **away from the base** (along the tool's heading).
  Positive roll rotates them counter-clockwise seen from above: roll +90 puts the
  moving finger 90° left of the heading.
- So for a grasp, put the TCP at the object's centre. Closing pushes the object a few
  mm toward the fixed finger.
- `gripper.opening` (measured) vs `gripper.commanded`: if you commanded closed and the
  opening stays well above 0.0, something is between the fingers (holding a 2.5–3.5 cm
  cube reads about 0.17–0.24; closed on nothing reads about 0.0). **Check it after the
  lift and again after the carry, before you release.** An opening near its closed-on-
  nothing value means the object is gone, so stop and look.
- Carry height: pointing straight down, z ≈ 0.065 is about the highest you can go.
  That still clears a 4 cm box rim with a 3 cm cube.

## Tips
- Good habit: approach above, descend slowly, close, lift, then check with the cameras.
- `yaw_deg` from `objects()` is the object's footprint rotation in [0, 90).
  For a cube, align the closing direction with a face normal.
