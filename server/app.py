"""Robot server: the ONLY process that commands the (simulated) arm.

It owns the physics and keeps running between agent scripts, so the arm stays
where it was left. Agents talk to it through harness.py over local HTTP/JSON.

    python -m server.app [--port 8765] [--no-record]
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

from server.ik import IK
from server.logger import RunLogger
from server.motion import CONTROL_DT, Refused, gripper_fraction, plan
from server.perception import SimSegmentationPerception
from server.recorder import FPS, EpisodeRecorder, to_lerobot_units
from server.scene import ARM_JOINTS, CAMERAS, GRIPPER_JOINT, ROOT, Scene

SETTLE_TIME = 0.3  # s of physics after each move so the scene comes to rest
VIEWER_SYNC_DT = 1 / 60  # s of sim time between viewer refreshes


class RobotServer:
    def __init__(self, record: bool = True, viewer: bool = False):
        self.use_viewer = viewer
        self.viewer = None
        self.scene = Scene(seed=0)
        self.perception = SimSegmentationPerception(self.scene)
        self.logger = RunLogger(ROOT / "runs")
        self.recorder = EpisodeRecorder(ROOT / "datasets" / "so101_sim_cube_in_box") if record else None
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

    # -------------------------------------------------------------------- API
    def observe(self) -> dict:
        result = {**self._state(), "images": self._frames()}
        self.logger.log_call("observe", {}, True, result)
        return result

    def objects(self) -> dict:
        result = {"objects": self.perception.detect()}
        self.logger.log_call("objects", {}, True, result)
        return result

    def move(self, waypoints) -> dict:
        try:
            traj = plan(self.ik, self._q_arm(), self.gripper_cmd, waypoints)
        except Refused as e:
            result = {"ok": False, "refused": str(e), **self._state()}
            self.logger.log_call("move", waypoints, False, result, reason=str(e))
            return result

        d = self.scene.data
        for q, g in zip(traj.arm, traj.gripper):
            for j, v in zip(ARM_JOINTS, q):
                d.actuator(j).ctrl[0] = v
            d.actuator(GRIPPER_JOINT).ctrl[0] = g
            self._step_physics(CONTROL_DT)
        self.gripper_cmd = float(traj.gripper[-1])
        self._step_physics(SETTLE_TIME)

        # How far the real joints ended from the commanded ones (e.g. blocked by contact).
        tracking_err = np.abs(self._q_arm() - traj.arm[-1]).max()
        result = {"ok": True,
                  "executed_s": round(len(traj.arm) * CONTROL_DT, 2),
                  "max_joint_tracking_error_deg": round(float(np.rad2deg(tracking_err)), 2),
                  **self._state(),
                  "images": self._frames()}
        self.logger.log_call("move", waypoints, True, result)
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
        run_dir = self.logger.new_episode(params.to_dict())
        if self.recorder is not None:
            self.recorder.start_episode(params)
        # The agent gets the task text but no privileged scene parameters.
        result = {"seed": seed, "task": params.task, "run_dir": str(run_dir.resolve()), **self._state()}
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
    args = parser.parse_args()
    robot = RobotServer(record=not args.no_record, viewer=args.viewer)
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
