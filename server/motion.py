"""Waypoint motion: validate a whole trajectory up front, then execute it.

A move request is a list of waypoints. Each waypoint says where the tool centre
point (TCP) should be at the END of a segment that takes `duration` seconds:

    {"pos": [x, y, z],      metres, world frame
     "pitch": 90,           degrees below horizontal (90 = straight down)
     "roll": 0,             degrees, wrist_roll joint angle
     "gripper": "open",     "open" | "closed" | 0.0..1.0 (fraction open); optional
     "duration": 1.5}       seconds, > 0

The planner interpolates in Cartesian space (straight lines, linear pitch/roll)
from the arm's current pose through every waypoint, solving IK every CONTROL_DT.
The move is refused - and nothing moves - if ANY sample fails a check:
    1. well-formed request
    2. target inside the workspace box
    3. IK finds a solution (reachable with that pitch)
    4. joint limits respected with a safety margin
    5. joint speeds below MAX_JOINT_SPEED
Safety lives here, in the server, never in agent code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from server.ik import IK
from server.scene import ARM_JOINTS

CONTROL_DT = 0.02                      # s, trajectory sample period (50 Hz)
MAX_JOINT_SPEED = 2.0                  # rad/s, conservative vs. STS3215 (~5 rad/s no-load)
JOINT_MARGIN = np.deg2rad(2.0)         # stay this far inside the hard limits
MAX_WAYPOINTS = 20
MAX_DURATION = 10.0                    # s per waypoint

# Workspace bounds for the TCP (metres). z_min keeps fingertips just above the table.
WORKSPACE = {"x": (-0.05, 0.45), "y": (-0.35, 0.35), "z": (0.005, 0.40)}

GRIPPER_CLOSED = -0.17                 # rad: commanding past contact makes it squeeze
GRIPPER_OPEN = 1.5                     # rad


class Refused(Exception):
    """A move that failed validation. Nothing moved.

    code:    one of REFUSAL_CODES, stable for programs to branch on
    message: human-readable explanation of what to fix
    details: structured extras (waypoint index, joint, value, limit, ...)
    """

    def __init__(self, code: str, message: str, **details):
        super().__init__(message)
        assert code in REFUSAL_CODES, code
        self.code, self.message, self.details = code, message, details

    def to_dict(self) -> dict:
        return {"code": self.code, "message": self.message, **self.details}


REFUSAL_CODES = {"invalid_request", "workspace", "unreachable", "joint_limit", "too_fast",
                 "budget_exhausted", "motion_disabled"}


@dataclass
class Trajectory:
    arm: np.ndarray        # (T, 5) joint targets
    gripper: np.ndarray    # (T,) gripper joint targets


def gripper_target(value) -> float:
    """Map 'open' / 'closed' / fraction-open to a gripper joint angle."""
    if value == "open":
        value = 1.0
    elif value == "closed":
        value = 0.0
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
        raise Refused("invalid_request", f"gripper must be 'open', 'closed' or a number in [0, 1], got {value!r}")
    return GRIPPER_CLOSED + float(value) * (GRIPPER_OPEN - GRIPPER_CLOSED)


def gripper_fraction(angle: float) -> float:
    """Inverse of gripper_target: joint angle -> fraction open (0 closed, 1 open)."""
    return float(np.clip((angle - GRIPPER_CLOSED) / (GRIPPER_OPEN - GRIPPER_CLOSED), 0, 1))


def _parse(i: int, wp):
    where = f"waypoint {i}"
    bad = lambda msg: Refused("invalid_request", f"{where}: {msg}", waypoint=i)
    if not isinstance(wp, dict):
        raise bad("must be a dict")
    unknown = set(wp) - {"pos", "pitch", "roll", "gripper", "duration"}
    if unknown:
        raise bad(f"unknown keys {sorted(unknown)}")
    try:
        pos = np.array(wp["pos"], dtype=float)
        pitch = float(wp["pitch"])
        roll = float(wp.get("roll", 0.0))
        duration = float(wp["duration"])
    except (KeyError, TypeError, ValueError) as e:
        raise bad(f"needs pos [x,y,z], pitch (deg), duration (s); optional roll (deg), gripper. "
                  f"Problem: {e!r}")
    if pos.shape != (3,) or not np.all(np.isfinite(pos)):
        raise bad("pos must be 3 finite numbers")
    if not 0.0 < duration <= MAX_DURATION:
        raise bad(f"duration must be in (0, {MAX_DURATION}] s, got {duration}")
    if not -90.0 <= pitch <= 90.0:
        raise bad(f"pitch must be in [-90, 90] deg, got {pitch}")
    for k, (axis, (lo, hi)) in enumerate(WORKSPACE.items()):
        if not lo <= pos[k] <= hi:
            raise Refused("workspace", f"{where}: {axis}={pos[k]:.3f} m is outside the workspace [{lo}, {hi}]",
                          waypoint=i, axis=axis, value=round(float(pos[k]), 4), limit=[lo, hi])
    return pos, np.deg2rad(pitch), np.deg2rad(roll), wp.get("gripper"), duration


def min_jerk(s: float) -> float:
    """Minimum-jerk time scaling: 0 -> 1 with zero velocity and acceleration at both ends."""
    return s * s * s * (10 - 15 * s + 6 * s * s)


def plan(ik: IK, q_now: np.ndarray, gripper_now: float, waypoints: list,
         max_speed: float = MAX_JOINT_SPEED, smooth: bool = False) -> Trajectory:
    """Validate and sample the full trajectory. Raises Refused on any problem.

    max_speed (rad/s) can be set lower than the default, e.g. for a first run on hardware.
    smooth: ease every segment in and out (minimum jerk) instead of constant speed, so
    the arm never starts or stops abruptly. Peak speed is 1.9x the average, so moves
    need longer durations to pass the speed check.
    """
    if not isinstance(waypoints, list) or not 1 <= len(waypoints) <= MAX_WAYPOINTS:
        raise Refused("invalid_request", f"waypoints must be a list of 1..{MAX_WAYPOINTS} dicts")

    # Stay JOINT_MARGIN inside the hard limits. If the arm already starts inside that
    # margin (a real arm resting folded against its stops), allow it there but never
    # further out, so a move away from the stop is still possible.
    lo = np.minimum(ik.lo + JOINT_MARGIN, q_now)
    hi = np.maximum(ik.hi - JOINT_MARGIN, q_now)
    pos0, pitch0, roll0 = ik.forward(q_now)
    q_prev, g_prev = q_now.copy(), gripper_now
    arm, grip = [], []

    for i, wp in enumerate(waypoints):
        pos1, pitch1, roll1, g_cmd, duration = _parse(i, wp)
        g1 = g_prev if g_cmd is None else gripper_target(g_cmd)
        n = max(1, int(round(duration / CONTROL_DT)))

        for k in range(1, n + 1):
            s = min_jerk(k / n) if smooth else k / n
            pos = (1 - s) * pos0 + s * pos1
            pitch = (1 - s) * pitch0 + s * pitch1
            roll = (1 - s) * roll0 + s * roll1
            at = (f"waypoint {i} ({100 * s:.0f}% of the way, pos={np.round(pos, 3).tolist()}, "
                  f"pitch={np.rad2deg(pitch):.0f} deg)")

            q = ik.solve(pos, pitch, roll, seed=q_prev)
            if q is None:
                hint = ""
                if np.rad2deg(pitch) > 75:
                    hint = (" Steep pitches only reach low heights (TCP z < ~0.07 m when pointing"
                            " straight down); use a smaller pitch (45-60) for higher points.")
                raise Refused("unreachable", f"unreachable at {at}.{hint}", waypoint=i,
                              fraction=round(s, 2), pos=np.round(pos, 4).tolist(),
                              pitch=round(float(np.rad2deg(pitch)), 1))

            bad = np.where((q < lo) | (q > hi))[0]
            if bad.size:
                j = bad[0]
                raise Refused("joint_limit", f"joint limit at {at}: {ARM_JOINTS[j]}={np.rad2deg(q[j]):.0f} deg, "
                              f"allowed [{np.rad2deg(lo[j]):.0f}, {np.rad2deg(hi[j]):.0f}]",
                              waypoint=i, fraction=round(s, 2), joint=ARM_JOINTS[j],
                              value=round(float(np.rad2deg(q[j])), 1),
                              limit=[round(float(np.rad2deg(lo[j])), 1), round(float(np.rad2deg(hi[j])), 1)])

            speed = np.abs(q - q_prev) / CONTROL_DT
            if speed.max() > max_speed:
                j = int(speed.argmax())
                need = duration * speed.max() / max_speed
                raise Refused("too_fast", f"too fast at {at}: {ARM_JOINTS[j]} would move at {speed.max():.1f} rad/s "
                              f"(limit {max_speed}). Use duration >= {need:.1f} s for waypoint {i}, "
                              f"or add an intermediate waypoint.",
                              waypoint=i, fraction=round(s, 2), joint=ARM_JOINTS[j],
                              value=round(float(speed.max()), 2), limit=max_speed,
                              min_duration_s=round(float(need), 1))

            arm.append(q)
            grip.append(g_prev + s * (g1 - g_prev))
            q_prev = q

        pos0, pitch0, roll0, g_prev = pos1, pitch1, roll1, g1

    return Trajectory(np.array(arm), np.array(grip))
