"""Robot server: the ONLY process that commands the arm (simulated or real).

It owns the robot (server/robot.py) and keeps running between agent scripts, so
the arm stays where it was left. Agents talk to it through harness.py over
local HTTP/JSON, and cannot tell which robot is behind it.

    python -m server.app [--port 8765] [--no-record] [--no-perception-noise]
                         [--feedback images|text] [--budget-steps 60] [--budget-sim-s 120]
    mjpython -m server.app --viewer      # also show a live MuJoCo viewer (macOS needs mjpython)

    # real SO-101 (read-only until --allow-motion; slower speed limit by default)
    python -m server.app --robot real --serial-port /dev/tty.usbmodemXXXX [--allow-motion]

Agent endpoints (all POST, JSON in / JSON out):
    /observe     camera images (saved PNG paths), joints, TCP pose, gripper, sim time
    /objects     perceived objects (see server/perception.py)
    /move        {"waypoints": [...]} -> executes all of it, or refuses with a reason
    /reset       {"seed": int} -> ends the current episode, starts a new randomised one

Evaluation endpoints (privileged sim state; NOT in harness.py):
    /eval/check_success   is the cube in the box? (sim only; the real arm has no ground truth)
    /eval/end_episode     {"failure_cause": str?, "success": bool?} label the episode and save it;
                          success defaults to check_success, and must be given by hand on the real arm

Recording: while the arm moves, frames are captured at 30 Hz into a LeRobot
dataset (server/recorder.py). An episode is saved, success or failure, when the
next reset() arrives, on /eval/end_episode, or when the server shuts down.

Single-threaded on purpose: one request at a time, so two scripts can never
command the arm concurrently.
"""

from __future__ import annotations

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

from dataclasses import dataclass

import numpy as np

from server.ik import IK
from server.logger import RunLogger
from server.motion import CONTROL_DT, MAX_JOINT_SPEED, Refused, gripper_fraction, plan
from server.perception import NoisyPerception, SimSegmentationPerception
from server.recorder import FPS, EpisodeRecorder
from server.robot import RealRobot, Robot, SimRobot
from server.scene import ARM_JOINTS, ROOT

SETTLE_TIME = 0.3  # s after each move so the arm and scene come to rest
REAL_MAX_JOINT_SPEED = 0.6  # rad/s: default on hardware until the setup is trusted

# Outcome detection uses only signals a real SO-101 also has: servo positions.
CLOSED_CMD = 0.1          # gripper command (fraction open) below this counts as "close"
EMPTY_OPENING = 0.05      # measured opening below this when closed = nothing between the fingers
BLOCKED_DEG = 5.0         # arm joint ending this far from its target = blocked by contact


@dataclass
class ServerConfig:
    record: bool = True            # write the LeRobot dataset
    viewer: bool = False           # live MuJoCo viewer (needs mjpython on macOS)
    perception_noise: bool = True  # corrupt objects() like a real detector
    feedback: str = "images"       # after each move: "images" (paths) or "text" (summary of changes)
    budget_steps: int = 60         # agent API calls per episode
    budget_sim_s: float = 120.0    # seconds of robot motion per episode
    budget_wall_s: float = 1800.0  # wall-clock seconds per episode (includes agent thinking)
    max_joint_speed: float = MAX_JOINT_SPEED  # rad/s, planner speed limit
    smooth: bool = False                      # minimum-jerk segments (on for the real arm)


class UnavailablePerception:
    """Real arm without a calibrated top camera or object list."""

    def detect(self) -> list[dict]:
        raise RuntimeError("objects() is not available: the operator has not set up config/top_camera.json "
                           "and config/objects.json. Use the camera images from observe().")


def real_perception(robot: RealRobot):
    """Colour detection in the top camera, if it is calibrated and objects are configured."""
    from server.color_perception import CAMERA_FILE, OBJECTS_FILE, CameraCalib, ColorPerception, ObjectSpec, RobotMask
    if not (CAMERA_FILE.exists() and OBJECTS_FILE.exists()):
        return UnavailablePerception()
    calib = CameraCalib.load()
    joints = lambda: np.array([*robot.q_arm(), robot.gripper_angle()])
    return ColorPerception(lambda: robot.images()["top"], calib, ObjectSpec.load_all(), RobotMask(calib, joints))


class RobotServer:
    def __init__(self, robot: Robot, config: ServerConfig = ServerConfig()):
        self.config = config
        self.robot = robot
        is_sim = isinstance(robot, SimRobot)
        if is_sim:
            base = SimSegmentationPerception(robot.scene)
            self.perception = NoisyPerception(base) if config.perception_noise else base
        else:
            self.perception = real_perception(robot)
        self.logger = RunLogger(ROOT / "runs")
        dataset = "so101_sim_cube_in_box" if is_sim else "so101_real_cube_in_box"
        self.recorder = EpisodeRecorder(ROOT / "datasets" / dataset) if config.record else None
        self.reset(seed=0)

    # ---------------------------------------------------------------- helpers
    def _q_arm(self) -> np.ndarray:
        return self.robot.q_arm()

    def _state(self) -> dict:
        """Proprioception only: things a real robot also knows about itself."""
        q = self._q_arm()
        pos, pitch, roll = self.ik.forward(q)
        grip = self.robot.gripper_angle()
        return {
            "joints_deg": {j: round(float(np.rad2deg(v)), 2) for j, v in zip(ARM_JOINTS, q)},
            "tcp": {"pos": [round(float(v), 4) for v in pos],
                    "pitch": round(float(np.rad2deg(pitch)), 1),
                    "roll": round(float(np.rad2deg(roll)), 1)},
            "gripper": {"opening": round(gripper_fraction(grip), 3),           # measured, 0..1
                        "commanded": round(gripper_fraction(self.gripper_cmd), 3)},
            "sim_time": round(self.robot.time, 3),  # robot clock: seconds of motion (sim or real)
        }

    def _frames(self) -> dict[str, str]:
        return self.logger.save_frames(self.robot.images())

    def _record_frame(self) -> None:
        """One dataset frame: both cameras, measured joints (state), commanded joints (action)."""
        self.recorder.add_frame(self.robot.images(), self.robot.lerobot_state(), self.robot.lerobot_action())

    def _on_tick(self, t: float) -> None:
        """Called by the robot every control tick: capture a dataset frame every 1/FPS s."""
        if self.recorder is not None and t >= self.next_frame_time - 1e-9:
            self._record_frame()
            self.next_frame_time += 1.0 / FPS

    def _end_episode(self, failure_cause: str | None = None, success: bool | None = None) -> dict | None:
        """Label the current episode and save it. Success comes from the privileged
        check in sim; on the real arm it must be given by hand (unlabelled = failure)."""
        if success is None:
            success = bool(self.check_success(log=False)["success"])
        labels = self.recorder.end_episode(success, failure_cause) if self.recorder is not None else None
        self.logger.log_call("eval/end_episode", {}, True,
                             {"success": success, "saved_to_dataset": labels is not None,
                              "episode_index": labels["episode_index"] if labels else None})
        return labels

    def _budget(self) -> dict:
        """What is left of this episode's budget. Included in every agent response."""
        c = self.config
        return {"steps_left": c.budget_steps - self.steps_used,
                "sim_time_left_s": round(c.budget_sim_s - (self.robot.time - self.sim_time0), 1),
                "wall_time_left_s": round(c.budget_wall_s - (time.perf_counter() - self.wall_time0), 1)}

    def _count_step(self) -> None:
        self.steps_used += 1

    def _summary(self, before: list[dict], after: list[dict], events: list[str]) -> str:
        """Short text description of what changed, from perception + proprioception only."""
        lines = []
        prev = {o["name"]: o for o in before}
        now = {o["name"]: o for o in after}
        for name, o in now.items():
            if name not in prev:
                lines.append(f"{name} now visible at {o['centroid'][:2]}")
                continue
            p, c = np.array(prev[name]["centroid"]), np.array(o["centroid"])
            if np.linalg.norm(c - p) > 0.01:
                lines.append(f"{name} moved {100 * np.linalg.norm(c - p):.1f} cm: "
                             f"{np.round(p[:2], 3).tolist()} -> {np.round(c[:2], 3).tolist()}, top_z {o['top_z']}")
        for name in prev.keys() - now.keys():
            lines.append(f"{name} no longer visible to the top camera (occluded, held, or missed)")
        st = self._state()
        g = st["gripper"]
        if g["commanded"] < CLOSED_CMD:
            grip = (f"gripper closed on something (opening {g['opening']})" if g["opening"] >= EMPTY_OPENING
                    else f"gripper closed on nothing (opening {g['opening']})")
        else:
            grip = f"gripper open (opening {g['opening']})"
        lines.append(f"TCP at {st['tcp']['pos']}, pitch {st['tcp']['pitch']}, roll {st['tcp']['roll']}; {grip}")
        if events:
            lines.append("events: " + ", ".join(events))
        return "; ".join(lines) if lines else "no visible change"

    # -------------------------------------------------------------------- API
    def observe(self) -> dict:
        self._count_step()
        result = {**self._state(), "images": self._frames(), "budget": self._budget()}
        self.logger.log_call("observe", {}, True, result)
        return result

    def objects(self) -> dict:
        self._count_step()
        result = {"objects": self.perception.detect(), "budget": self._budget()}
        self.logger.log_call("objects", {}, True, result)
        return result

    def move(self, waypoints) -> dict:
        self._count_step()
        try:
            if not getattr(self.robot, "allow_motion", True):
                raise Refused("motion_disabled", "the real arm is in read-only mode (torque off); "
                              "the operator must restart the server with --allow-motion")
            b = self._budget()
            if b["steps_left"] < 0 or b["sim_time_left_s"] <= 0 or b["wall_time_left_s"] <= 0:
                raise Refused("budget_exhausted", f"episode budget used up: {b}")
            traj = plan(self.ik, self._q_arm(), self.gripper_cmd, waypoints,
                        max_speed=self.config.max_joint_speed, smooth=self.config.smooth)
            if len(traj.arm) * CONTROL_DT > b["sim_time_left_s"]:
                raise Refused("budget_exhausted", f"move takes {len(traj.arm) * CONTROL_DT:.1f} s but only "
                              f"{b['sim_time_left_s']} s of motion budget is left")
        except Refused as e:
            result = {"ok": False, "code": e.code, "refused": e.message, "details": e.details,
                      **self._state(), "budget": self._budget()}
            self.logger.log_call("move", waypoints, False, result, reason=e.message)
            return result

        text_mode = self.config.feedback == "text"
        objects_before = self.perception.detect() if text_mode else []
        opening0 = gripper_fraction(self.robot.gripper_angle())
        holding0 = gripper_fraction(self.gripper_cmd) < CLOSED_CMD and opening0 >= EMPTY_OPENING
        closing = gripper_fraction(self.gripper_cmd) >= CLOSED_CMD

        for q, g in zip(traj.arm, traj.gripper):
            self.robot.command(q, g)
            self.robot.advance(CONTROL_DT, self._on_tick)
        self.gripper_cmd = float(traj.gripper[-1])
        self.robot.advance(SETTLE_TIME, self._on_tick)

        # Outcome events, from servo positions only (available on the real arm too).
        tracking_err = float(np.rad2deg(np.abs(self._q_arm() - traj.arm[-1]).max()))
        opening1 = gripper_fraction(self.robot.gripper_angle())
        closed_now = gripper_fraction(self.gripper_cmd) < CLOSED_CMD
        events = []
        if tracking_err > BLOCKED_DEG:
            events.append("blocked")       # an arm joint couldn't reach its target
        if closed_now and closing and opening1 < EMPTY_OPENING:
            events.append("grasp_missed")  # closed this move and nothing is between the fingers
        if closed_now and holding0 and opening1 < EMPTY_OPENING:
            events.append("grasp_lost")    # was holding something, now the fingers are empty

        frames = self._frames()  # always saved for the log, even in text mode
        result = {"ok": True, "code": events[0] if events else "ok", "events": events,
                  "executed_s": round(len(traj.arm) * CONTROL_DT, 2),
                  "max_joint_tracking_error_deg": round(tracking_err, 2),
                  **self._state()}
        if text_mode:
            result["summary"] = self._summary(objects_before, self.perception.detect(), events)
        else:
            result["images"] = frames
        result["budget"] = self._budget()
        self.logger.log_call("move", waypoints, True, {**result, "frames": frames})
        return result

    def reset(self, seed: int = 0) -> dict:
        if self.logger.dir is not None:
            self._end_episode()  # close out the previous episode (kept even if it failed)
        params = self.robot.reset(seed)
        self.ik = IK(self.robot.model)  # the sim model is rebuilt on every reset
        limits = self.robot.joint_limits()
        if limits is not None:  # real arm: its calibrated ranges can be tighter than the model's
            self.ik.lo = np.maximum(self.ik.lo, limits[0])
            self.ik.hi = np.minimum(self.ik.hi, limits[1])
        # One 30 Hz schedule per episode on the robot clock. In sim, time only advances
        # inside move(), so pauses between moves never show up as gaps or short frames.
        self.next_frame_time = self.robot.time
        self.gripper_cmd = self.robot.commanded_gripper()
        if isinstance(self.perception, NoisyPerception):
            self.perception.reseed(seed)
        self.steps_used, self.sim_time0, self.wall_time0 = 0, self.robot.time, time.perf_counter()
        run_dir = self.logger.new_episode({**params.to_dict(), "config": vars(self.config)})
        if self.recorder is not None:
            self.recorder.start_episode(params)
        # The agent gets the task text but no privileged scene parameters.
        result = {"seed": seed, "task": params.task, "run_dir": str(run_dir.resolve()), **self._state(),
                  "feedback": self.config.feedback, "budget": self._budget()}
        self.logger.log_call("reset", {"seed": seed}, True, result)
        return result

    def check_success(self, log: bool = True) -> dict:
        """Privileged ground truth (sim only). EVAL ONLY."""
        result = self.robot.check_success()
        if log:
            self.logger.log_call("eval/check_success", {}, True, result)
        return result

    def end_episode(self, failure_cause: str | None = None, success: bool | None = None) -> dict:
        """EVAL ONLY: label + save now. Further moves start a fresh unlabelled episode."""
        episode = self.recorder.params if self.recorder is not None else None
        labels = self._end_episode(failure_cause, success)
        if self.recorder is not None:
            self.recorder.start_episode(episode)
        return {"labels": labels}

    def shutdown(self) -> None:
        try:
            self._end_episode()
            if self.recorder is not None:
                self.recorder.close()
        finally:
            self.robot.close()  # real arm: torque off


def make_handler(robot: RobotServer):
    routes = {
        "/observe": lambda body: robot.observe(),
        "/objects": lambda body: robot.objects(),
        "/move": lambda body: robot.move(body.get("waypoints")),
        "/reset": lambda body: robot.reset(int(body.get("seed", 0))),
        "/eval/check_success": lambda body: robot.check_success(),
        "/eval/end_episode": lambda body: robot.end_episode(body.get("failure_cause"), body.get("success")),
    }

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            route = routes.get(self.path)
            if route is None:
                return self._reply(404, {"error": f"unknown endpoint {self.path}"})
            try:
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length) or b"{}")
                self._reply(200, route(body))
            except Exception as e:  # report, don't crash the server
                self._reply(400, {"error": f"{type(e).__name__}: {e}"})

        def _reply(self, code: int, payload: dict):
            data = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, fmt, *args):  # keep stdout quiet; calls are logged to runs/
            pass

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-record", action="store_true", help="don't write the LeRobot dataset")
    parser.add_argument("--viewer", action="store_true", help="show a live MuJoCo viewer (run with mjpython)")
    parser.add_argument("--no-perception-noise", action="store_true", help="exact objects() output")
    parser.add_argument("--feedback", choices=["images", "text"], default="images",
                        help="after each move return image paths or a text summary of changes")
    parser.add_argument("--budget-steps", type=int, default=ServerConfig.budget_steps)
    parser.add_argument("--budget-sim-s", type=float, default=ServerConfig.budget_sim_s)
    parser.add_argument("--budget-wall-s", type=float, default=ServerConfig.budget_wall_s)
    parser.add_argument("--robot", choices=["sim", "real"], default="sim")
    parser.add_argument("--serial-port", help="real arm: e.g. /dev/tty.usbmodem58760431541")
    parser.add_argument("--robot-id", default="my_follower", help="real arm: LeRobot calibration id")
    parser.add_argument("--task", default="put the cube in the box", help="real arm: task text")
    parser.add_argument("--allow-motion", action="store_true", help="real arm: enable torque and motion")
    parser.add_argument("--top-cam", type=int, default=1, help="real arm: OpenCV index of the top camera")
    parser.add_argument("--wrist-cam", type=int, default=0, help="real arm: OpenCV index of the wrist camera")
    parser.add_argument("--max-joint-speed", type=float, default=None,
                        help=f"rad/s (default {MAX_JOINT_SPEED} sim, {REAL_MAX_JOINT_SPEED} real)")
    args = parser.parse_args()

    if args.robot == "real":
        if not args.serial_port:
            parser.error("--robot real needs --serial-port (see `lerobot-find-port`)")
        hw = RealRobot(args.serial_port, robot_id=args.robot_id, task=args.task, allow_motion=args.allow_motion,
                       cameras={"top": args.top_cam, "wrist": args.wrist_cam})
        if not hw.map.verified:
            print("WARNING: config/real_joint_map.json is not verified; check it with scripts/real_check.py",
                  flush=True)
    else:
        hw = SimRobot(viewer=args.viewer)
    speed = args.max_joint_speed or (REAL_MAX_JOINT_SPEED if args.robot == "real" else MAX_JOINT_SPEED)
    robot = RobotServer(hw, ServerConfig(record=not args.no_record, viewer=args.viewer,
                                         perception_noise=not args.no_perception_noise,
                                         feedback=args.feedback, budget_steps=args.budget_steps,
                                         budget_sim_s=args.budget_sim_s, budget_wall_s=args.budget_wall_s,
                                         max_joint_speed=speed, smooth=args.robot == "real"))
    server = HTTPServer(("127.0.0.1", args.port), make_handler(robot))
    print(f"robot server listening on http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        print("saving last episode and finalising dataset...", flush=True)
        robot.shutdown()


if __name__ == "__main__":
    main()
