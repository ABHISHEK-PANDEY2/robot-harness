"""Client for the robot server. This is the agent's entire interface to the robot.

    from harness import observe, objects, move, reset

    reset(seed=0)
    print(objects())
    move([{"pos": [0.2, 0.0, 0.10], "pitch": 60, "duration": 1.5}])
    obs = observe()          # look at obs["images"]["top"] and ["wrist"]

See AGENT.md for units, frames, limits and rules. The server must be running:
    python -m server.app
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

SERVER = os.environ.get("ROBOT_SERVER", "http://127.0.0.1:8765")


class MoveRefused(Exception):
    """The server refused a move. Nothing moved.

    e.code     stable reason: invalid_request | workspace | unreachable | joint_limit
               | too_fast | budget_exhausted | motion_disabled
    e.details  structured extras (waypoint index, joint, value, limit, ...)
    str(e)     human-readable explanation of what to fix
    """

    def __init__(self, result: dict):
        super().__init__(f"[{result.get('code')}] {result.get('refused')}")
        self.code = result.get("code")
        self.details = result.get("details", {})
        self.result = result


def _call(endpoint: str, payload: dict | None = None) -> dict:
    req = urllib.request.Request(
        SERVER + endpoint,
        data=json.dumps(payload or {}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(json.loads(e.read()).get("error", str(e))) from None
    except urllib.error.URLError:
        raise RuntimeError(f"robot server not reachable at {SERVER}; start it with "
                           f"`python -m server.app`") from None


def observe() -> dict:
    """Save both camera images and return robot state.

    Returns {"images": {"top": path, "wrist": path}, "joints_deg": {...},
             "tcp": {"pos", "pitch", "roll"}, "gripper": {"opening", "commanded"}, "sim_time",
             "budget": {"steps_left", "sim_time_left_s", "wall_time_left_s"}}
    """
    return _call("/observe")


def objects() -> list[dict]:
    """Objects visible to the top camera: id, name, centroid, size, yaw_deg, top_z, ...

    Like a real detector, this is noisy: a few mm of position error, some size
    error, and occasionally an object is missed. Call it again if in doubt.
    """
    return _call("/objects")["objects"]


def move(waypoints: list[dict], raise_on_refusal: bool = True) -> dict:
    """Execute a whole trajectory, or refuse it (nothing moves).

    Each waypoint: {"pos": [x,y,z], "pitch": deg, "roll": deg (optional),
                    "gripper": "open" | "closed" | 0..1 (optional), "duration": s}
    On success returns state after the move plus:
        "code":    "ok" or the first event below
        "events":  list of "blocked" (an arm joint didn't reach its target),
                   "grasp_missed" (closed this move, nothing between the fingers),
                   "grasp_lost" (was holding something, fingers now empty)
        "images":  camera paths, or "summary": text of what changed (server setting)
        "budget":  what is left of this episode
    On refusal raises MoveRefused (or returns {"ok": False, "code", "refused",
    "details"} if raise_on_refusal=False).
    """
    result = _call("/move", {"waypoints": waypoints})
    if not result["ok"] and raise_on_refusal:
        raise MoveRefused(result)
    return result


def reset(seed: int = 0) -> dict:
    """Start a new episode: arm to home, objects re-randomised with this seed."""
    return _call("/reset", {"seed": seed})
