"""Robot server: the ONLY process that commands the (simulated) arm.

It owns the physics and keeps running between agent scripts, so the arm stays
where it was left. Agents talk to it through harness.py over local HTTP/JSON.

    python -m server.app [--port 8765] [--no-record] [--no-perception-noise]
                         [--feedback images|text] [--budget-steps 60] [--budget-sim-s 120]
    mjpython -m server.app --viewer      # also show a live MuJoCo viewer (macOS needs mjpython)

Agent endpoints (all POST, JSON in / JSON out):
    /observe     camera images (saved PNG paths), joints, TCP pose, gripper, sim time
    /objects     perceived objects (see server/perception.py)
    /move        {"waypoints": [...]} -> executes all of it, or refuses with a reason
    /reset       {"seed": int} -> ends the current episode, starts a new randomised one

Evaluation endpoints (privileged sim state; NOT in harness.py):
    /eval/check_success   is the cube in the box?
    /eval/end_episode     {"failure_cause": str?} label the episode with check_success and save it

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

import mujoco
import numpy as np

from dataclasses import dataclass

from server.ik import IK
from server.logger import RunLogger
from server.motion import CONTROL_DT, Refused, gripper_fraction, plan
from server.perception import NoisyPerception, SimSegmentationPerception
from server.recorder import FPS, EpisodeRecorder, to_lerobot_units
from server.scene import ARM_JOINTS, CAMERAS, GRIPPER_JOINT, ROOT, Scene

SETTLE_TIME = 0.3  # s of physics after each move so the scene comes to rest
VIEWER_SYNC_DT = 1 / 60  # s of sim time between viewer refreshes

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


class RobotServer:
    def __init__(self, config: ServerConfig = ServerConfig()):
        self.config = config
        self.use_viewer = config.viewer
        self.viewer = None
        self.scene = Scene(seed=0)
        base = SimSegmentationPerception(self.scene)
        self.perception = NoisyPerception(base) if config.perception_noise else base
        self.logger = RunLogger(ROOT / "runs")
        self.recorder = (EpisodeRecorder(ROOT / "datasets" / "so101_sim_cube_in_box")
                         if config.record else None)
        self.reset(seed=0)

    # ---------------------------------------------------------------- helpers
    def _q_arm(self) -> np.ndarray:
        return np.array([self.scene.data.joint(j).qpos[0] for j in ARM_JOINTS])

    def _state(self) -> dict:
        """Proprioception only: things a real robot also knows about itself."""
        d = self.scene.data
        q = self._q_arm()
        pos, pitch, roll = self.ik.forward(q)
        grip = d.joint(GRIPPER_JOINT).qpos[0]
        return {
            "joints_deg": {j: round(float(np.rad2deg(v)), 2) for j, v in zip(ARM_JOINTS, q)},
            "tcp": {"pos": [round(float(v), 4) for v in pos],
                    "pitch": round(float(np.rad2deg(pitch)), 1),
                    "roll": round(float(np.rad2deg(roll)), 1)},
            "gripper": {"opening": round(gripper_fraction(grip), 3),           # measured, 0..1
                        "commanded": round(gripper_fraction(self.gripper_cmd), 3)},
            "sim_time": round(float(d.time), 3),
        }

    def _frames(self) -> dict[str, str]:
        return self.logger.save_frames({cam: self.scene.render(cam) for cam in CAMERAS})

    def _record_frame(self) -> None:
        """One dataset frame: both cameras, measured joints (state), commanded joints (action)."""
        m, d = self.scene.model, self.scene.data
        grip_range = tuple(m.joint(GRIPPER_JOINT).range)
        state = to_lerobot_units(self._q_arm(), d.joint(GRIPPER_JOINT).qpos[0], grip_range)
        ctrl = np.array([d.actuator(j).ctrl[0] for j in ARM_JOINTS])
        action = to_lerobot_units(ctrl, d.actuator(GRIPPER_JOINT).ctrl[0], grip_range)
        self.recorder.add_frame({cam: self.scene.render(cam) for cam in CAMERAS}, state, action)

    def _step_physics(self, seconds: float) -> None:
        """Advance physics; while recording, capture a frame every 1/FPS s of sim time.

        With the live viewer on, the motion is also paced to real time so a human can watch.
        """
        m, d = self.scene.model, self.scene.data
        viewer = self.viewer if self.viewer is not None and self.viewer.is_running() else None
        wall0, sim0, next_sync = time.perf_counter(), d.time, d.time
        for _ in range(int(round(seconds / m.opt.timestep))):
            if self.recorder is not None and d.time >= self.next_frame_time - 1e-9:
                self._record_frame()
                self.next_frame_time += 1.0 / FPS
            mujoco.mj_step(m, d)
            if viewer is not None and d.time >= next_sync:
                viewer.sync()
                next_sync += VIEWER_SYNC_DT
                ahead = (d.time - sim0) - (time.perf_counter() - wall0)
                if ahead > 0:
                    time.sleep(ahead)

    def _open_viewer(self) -> None:
        """(Re)open the live viewer on the current model; it is rebuilt on every reset."""
        if not self.use_viewer:
            return
        import mujoco.viewer
        if self.viewer is not None:
            self.viewer.close()  # asynchronous: wait until the old window is really gone
            deadline = time.perf_counter() + 5.0
            while self.viewer.is_running() and time.perf_counter() < deadline:
                time.sleep(0.05)
        for attempt in range(20):
            try:
                self.viewer = mujoco.viewer.launch_passive(self.scene.model, self.scene.data)
                break
            except RuntimeError:  # "another MuJoCo viewer is already open": still closing
                if attempt == 19:
                    raise
                time.sleep(0.1)
        # A three-quarter view of the workspace from the front-left.
        self.viewer.cam.lookat[:] = [0.15, -0.02, 0.05]
        self.viewer.cam.distance = 0.75
        self.viewer.cam.azimuth = 200
        self.viewer.cam.elevation = -30
        self.viewer.sync()

    def _end_episode(self, failure_cause: str | None = None) -> dict | None:
        """Label the current episode with the privileged success check and save it."""
        success = self.check_success(log=False)["success"]
        labels = self.recorder.end_episode(success, failure_cause) if self.recorder is not None else None
        self.logger.log_call("eval/end_episode", {}, True,
                             {"success": success, "saved_to_dataset": labels is not None,
                              "episode_index": labels["episode_index"] if labels else None})
        return labels

    def _budget(self) -> dict:
        """What is left of this episode's budget. Included in every agent response."""
        c = self.config
        return {"steps_left": c.budget_steps - self.steps_used,
                "sim_time_left_s": round(c.budget_sim_s - (self.scene.data.time - self.sim_time0), 1),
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
            b = self._budget()
            if b["steps_left"] < 0 or b["sim_time_left_s"] <= 0 or b["wall_time_left_s"] <= 0:
                raise Refused("budget_exhausted", f"episode budget used up: {b}")
            traj = plan(self.ik, self._q_arm(), self.gripper_cmd, waypoints)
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
        d = self.scene.data
        opening0 = gripper_fraction(d.joint(GRIPPER_JOINT).qpos[0])
        holding0 = gripper_fraction(self.gripper_cmd) < CLOSED_CMD and opening0 >= EMPTY_OPENING
        closing = gripper_fraction(self.gripper_cmd) >= CLOSED_CMD

        d = self.scene.data
        for q, g in zip(traj.arm, traj.gripper):
            for j, v in zip(ARM_JOINTS, q):
                d.actuator(j).ctrl[0] = v
            d.actuator(GRIPPER_JOINT).ctrl[0] = g
            self._step_physics(CONTROL_DT)
        self.gripper_cmd = float(traj.gripper[-1])
        self._step_physics(SETTLE_TIME)

        # Outcome events, from servo positions only (available on the real arm too).
        tracking_err = float(np.rad2deg(np.abs(self._q_arm() - traj.arm[-1]).max()))
        opening1 = gripper_fraction(d.joint(GRIPPER_JOINT).qpos[0])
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
        params = self.scene.reset(seed)
        self.ik = IK(self.scene.model)  # the model was rebuilt
        # One 30 Hz sim-time schedule per episode. Sim time only advances inside
        # move(), so pauses between moves never show up as gaps or short frames.
        self.next_frame_time = self.scene.data.time
        self._open_viewer()
        self.gripper_cmd = float(self.scene.data.actuator(GRIPPER_JOINT).ctrl[0])
        if isinstance(self.perception, NoisyPerception):
            self.perception.reseed(seed)
        self.steps_used, self.sim_time0, self.wall_time0 = 0, self.scene.data.time, time.perf_counter()
        run_dir = self.logger.new_episode({**params.to_dict(), "config": vars(self.config)})
        if self.recorder is not None:
            self.recorder.start_episode(params)
        # The agent gets the task text but no privileged scene parameters.
        result = {"seed": seed, "task": params.task, "run_dir": str(run_dir.resolve()), **self._state(),
                  "feedback": self.config.feedback, "budget": self._budget()}
        self.logger.log_call("reset", {"seed": seed}, True, result)
        return result

    def check_success(self, log: bool = True) -> dict:
        """Privileged: reads the true cube pose from the simulator. EVAL ONLY."""
        m, d, p = self.scene.model, self.scene.data, self.scene.params
        cube = d.body("cube").xpos
        box = m.body("box").pos
        inside_xy = bool(np.all(np.abs(cube[:2] - box[:2]) < p.box_inner_half))
        below_rim = bool(cube[2] < p.box_height)
        result = {"success": inside_xy and below_rim, "inside_xy": inside_xy, "below_rim": below_rim}
        if log:
            self.logger.log_call("eval/check_success", {}, True, result)
        return result

    def end_episode(self, failure_cause: str | None = None) -> dict:
        """EVAL ONLY: label + save now. Further moves start a fresh unlabelled episode."""
        labels = self._end_episode(failure_cause)
        if self.recorder is not None:
            self.recorder.start_episode(self.scene.params)
        return {"labels": labels}

    def shutdown(self) -> None:
        if self.viewer is not None:
            self.viewer.close()
        self._end_episode()
        if self.recorder is not None:
            self.recorder.close()


def make_handler(robot: RobotServer):
    routes = {
        "/observe": lambda body: robot.observe(),
        "/objects": lambda body: robot.objects(),
        "/move": lambda body: robot.move(body.get("waypoints")),
        "/reset": lambda body: robot.reset(int(body.get("seed", 0))),
        "/eval/check_success": lambda body: robot.check_success(),
        "/eval/end_episode": lambda body: robot.end_episode(body.get("failure_cause")),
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
    args = parser.parse_args()
    robot = RobotServer(ServerConfig(record=not args.no_record, viewer=args.viewer,
                                     perception_noise=not args.no_perception_noise,
                                     feedback=args.feedback, budget_steps=args.budget_steps,
                                     budget_sim_s=args.budget_sim_s, budget_wall_s=args.budget_wall_s))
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
