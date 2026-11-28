"""Robot backends: the server talks to the arm only through this interface.

    SimRobot   MuJoCo scene (server/scene.py), randomised on every reset
    RealRobot  a physical SO-101 through LeRobot's SOFollower driver

Everything above this layer (planner, IK, safety checks, events, logging,
recording, harness.py) is identical for both. Joint angles cross this
interface in the MODEL's convention (radians, Menagerie zero pose), so IK and
the planner never need to know which robot is attached.

The real arm is read-only (torque off) unless it is created with
allow_motion=True, so a fresh setup can be checked by moving the arm by hand.
"""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import mujoco
import numpy as np

from server.recorder import to_lerobot_units
from server.scene import ARM_JOINTS, CAMERAS, GRIPPER_JOINT, IMAGE_H, IMAGE_W, ROBOT_XML, ROOT, Scene

TickFn = Callable[[float], None]  # called with the robot clock (s) on every control tick


class Robot(ABC):
    """What the server needs from an arm. Angles are model radians."""

    model: mujoco.MjModel  # kinematic model used for IK / forward kinematics

    @abstractmethod
    def q_arm(self) -> np.ndarray:
        """Measured angles of the 5 arm joints."""

    @abstractmethod
    def gripper_angle(self) -> float:
        """Measured gripper joint angle."""

    @abstractmethod
    def command(self, q_arm: np.ndarray, gripper: float) -> None:
        """Set joint targets. They are sent to the servos while advance() runs."""

    @abstractmethod
    def commanded_gripper(self) -> float:
        """Current gripper target angle."""

    @abstractmethod
    def advance(self, seconds: float, on_tick: TickFn) -> None:
        """Run the control loop for `seconds` of robot time."""

    @property
    @abstractmethod
    def time(self) -> float:
        """Robot clock in seconds: sim time, or wall time since connect on the real arm."""

    @abstractmethod
    def images(self) -> dict[str, np.ndarray]:
        """Latest RGB frame per camera (H x W x 3, uint8)."""

    @abstractmethod
    def reset(self, seed: int):
        """Start a new episode. Returns an object with .seed, .task and .to_dict()."""

    @abstractmethod
    def lerobot_state(self) -> np.ndarray:
        """Measured joints in LeRobot SO-101 units (deg, gripper 0..100) for the dataset."""

    @abstractmethod
    def lerobot_action(self) -> np.ndarray:
        """Commanded joints in LeRobot SO-101 units."""

    def check_success(self) -> dict:
        """Privileged ground truth. EVAL ONLY. The real arm has none: label by hand."""
        return {"success": None, "note": "no ground truth on the real arm; pass success to end_episode"}

    def close(self) -> None:
        pass


# --------------------------------------------------------------------- sim
class SimRobot(Robot):
    VIEWER_SYNC_DT = 1 / 60  # s of sim time between viewer refreshes

    def __init__(self, viewer: bool = False):
        self.scene = Scene(seed=0)
        self.use_viewer = viewer
        self.viewer = None

    @property
    def model(self) -> mujoco.MjModel:
        return self.scene.model  # rebuilt on every reset

    def q_arm(self) -> np.ndarray:
        return np.array([self.scene.data.joint(j).qpos[0] for j in ARM_JOINTS])

    def gripper_angle(self) -> float:
        return float(self.scene.data.joint(GRIPPER_JOINT).qpos[0])

    def command(self, q_arm: np.ndarray, gripper: float) -> None:
        d = self.scene.data
        for j, v in zip(ARM_JOINTS, q_arm):
            d.actuator(j).ctrl[0] = v
        d.actuator(GRIPPER_JOINT).ctrl[0] = gripper

    def commanded_gripper(self) -> float:
        return float(self.scene.data.actuator(GRIPPER_JOINT).ctrl[0])

    def advance(self, seconds: float, on_tick: TickFn) -> None:
        """Step physics. With the live viewer on, pace to real time so a human can watch."""
        m, d = self.scene.model, self.scene.data
        viewer = self.viewer if self.viewer is not None and self.viewer.is_running() else None
        wall0, sim0, next_sync = time.perf_counter(), d.time, d.time
        for _ in range(int(round(seconds / m.opt.timestep))):
            on_tick(d.time)
            mujoco.mj_step(m, d)
            if viewer is not None and d.time >= next_sync:
                viewer.sync()
                next_sync += self.VIEWER_SYNC_DT
                ahead = (d.time - sim0) - (time.perf_counter() - wall0)
                if ahead > 0:
                    time.sleep(ahead)

    @property
    def time(self) -> float:
        return float(self.scene.data.time)

    def images(self) -> dict[str, np.ndarray]:
        return {cam: self.scene.render(cam) for cam in CAMERAS}

    def reset(self, seed: int):
        params = self.scene.reset(seed)
        self._open_viewer()
        return params

    def _grip_range(self) -> tuple:
        return tuple(self.scene.model.joint(GRIPPER_JOINT).range)

    def lerobot_state(self) -> np.ndarray:
        return to_lerobot_units(self.q_arm(), self.gripper_angle(), self._grip_range())

    def lerobot_action(self) -> np.ndarray:
        d = self.scene.data
        ctrl = np.array([d.actuator(j).ctrl[0] for j in ARM_JOINTS])
        return to_lerobot_units(ctrl, self.commanded_gripper(), self._grip_range())

    def check_success(self) -> dict:
        """Privileged: reads the true cube pose from the simulator. EVAL ONLY."""
        m, d, p = self.scene.model, self.scene.data, self.scene.params
        cube, box = d.body("cube").xpos, m.body("box").pos
        inside_xy = bool(np.all(np.abs(cube[:2] - box[:2]) < p.box_inner_half))
        below_rim = bool(cube[2] < p.box_height)
        return {"success": inside_xy and below_rim, "inside_xy": inside_xy, "below_rim": below_rim}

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

    def close(self) -> None:
        if self.viewer is not None:
            self.viewer.close()


# -------------------------------------------------------------------- real
JOINT_MAP_FILE = ROOT / "config" / "real_joint_map.json"


@dataclass
class JointMap:
    """LeRobot degrees <-> model radians, per arm joint:  model_deg = sign * lerobot_deg + offset_deg.

    LeRobot puts 0 deg at the middle of each joint's calibrated range; the model has
    its own zero pose and axis directions. The defaults (sign +1, offset 0) are a
    GUESS until checked on the hardware with scripts/real_check.py, which mirrors the
    arm in the sim so a wrong sign or offset is obvious. Gripper: LeRobot 0..100 maps
    linearly onto the model's gripper range.
    """
    sign: dict[str, float] = field(default_factory=lambda: {j: 1.0 for j in ARM_JOINTS})
    offset_deg: dict[str, float] = field(default_factory=lambda: {j: 0.0 for j in ARM_JOINTS})
    verified: bool = False  # set to true by hand once checked on the arm

    @classmethod
    def load(cls, path: Path = JOINT_MAP_FILE) -> "JointMap":
        return cls(**json.loads(path.read_text())) if path.exists() else cls()

    def save(self, path: Path = JOINT_MAP_FILE) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n")

    def to_model(self, lerobot_deg: dict[str, float]) -> np.ndarray:
        return np.deg2rad([self.sign[j] * lerobot_deg[j] + self.offset_deg[j] for j in ARM_JOINTS])

    def to_lerobot(self, q_arm: np.ndarray) -> dict[str, float]:
        return {j: (float(np.rad2deg(q)) - self.offset_deg[j]) / self.sign[j] for j, q in zip(ARM_JOINTS, q_arm)}


@dataclass
class RealEpisode:
    """The real scene can't be randomised by software: an episode is a seed label + task text."""
    seed: int
    task: str

    def to_dict(self) -> dict:
        return {"seed": self.seed, "task": self.task, "robot": "real"}


class RealRobot(Robot):
    """A physical SO-101 follower arm via LeRobot.

    Read-only (torque off) unless allow_motion=True. Every joint target is also
    clamped by LeRobot's max_relative_target, a per-tick step limit applied right
    before the servo write, independent of the planner's own speed check.
    """

    MAX_STEP_DEG = 3.0  # per control tick (50 Hz): at most 150 deg/s even if the planner were wrong

    def __init__(self, port: str, robot_id: str = "my_follower", task: str = "put the cube in the box",
                 allow_motion: bool = False, cameras: dict[str, int] | None = None,
                 control_dt: float = 0.02, arm=None):
        self.model = mujoco.MjModel.from_xml_path(str(ROBOT_XML))  # kinematics only, no scene
        g_lo, g_hi = self.model.joint(GRIPPER_JOINT).range
        self.grip_range = (float(g_lo), float(g_hi))
        self.map = JointMap.load()
        self.allow_motion = allow_motion
        self.task = task
        self.control_dt = control_dt
        # Real cameras (from the project brief): index 0 = wrist, index 1 = top, MJPG 640x480.
        cameras = {"wrist": 0, "top": 1} if cameras is None else cameras
        self.camera_names = list(cameras)

        self.arm = arm if arm is not None else self._connect(port, robot_id, cameras)
        if not allow_motion:
            self.arm.bus.disable_torque()  # read-only: the arm can be moved by hand
        self.t0 = time.perf_counter()
        self._read()
        self.target = self._measured_lerobot()  # hold where it is

    @staticmethod
    def _connect(port: str, robot_id: str, cameras: dict[str, int]):
        from lerobot.cameras.opencv import OpenCVCameraConfig
        from lerobot.robots.so_follower import SO101FollowerConfig, SOFollower

        cam_cfg = {name: OpenCVCameraConfig(index_or_path=idx, fps=30, width=IMAGE_W, height=IMAGE_H,
                                            fourcc="MJPG")
                   for name, idx in cameras.items()}
        cfg = SO101FollowerConfig(port=port, id=robot_id, cameras=cam_cfg, use_degrees=True,
                                  max_relative_target=RealRobot.MAX_STEP_DEG)
        arm = SOFollower(cfg)
        arm.connect(calibrate=False)  # never start an interactive calibration from the server
        if not arm.is_calibrated:
            arm.disconnect()
            raise RuntimeError("arm is not calibrated: run `lerobot-calibrate --robot.type=so101_follower "
                               f"--robot.port={port} --robot.id={robot_id}` first")
        return arm

    def _read(self) -> None:
        self.obs, self.obs_time = self.arm.get_observation(), time.perf_counter()

    # LeRobot-unit helpers
    def _measured_lerobot(self) -> dict[str, float]:
        return {m: float(self.obs[f"{m}.pos"]) for m in ARM_JOINTS + [GRIPPER_JOINT]}

    def _grip_to_model(self, v: float) -> float:
        lo, hi = self.grip_range
        return lo + (v / 100.0) * (hi - lo)

    def _grip_to_lerobot(self, angle: float) -> float:
        lo, hi = self.grip_range
        return float(np.clip(100.0 * (angle - lo) / (hi - lo), 0, 100))

    # Robot interface
    def q_arm(self) -> np.ndarray:
        return self.map.to_model(self._measured_lerobot())

    def gripper_angle(self) -> float:
        return self._grip_to_model(self._measured_lerobot()[GRIPPER_JOINT])

    def command(self, q_arm: np.ndarray, gripper: float) -> None:
        if not self.allow_motion:
            raise RuntimeError("real arm is read-only; restart the server with --allow-motion to move it")
        self.target = {**self.map.to_lerobot(q_arm), GRIPPER_JOINT: self._grip_to_lerobot(gripper)}

    def commanded_gripper(self) -> float:
        return self._grip_to_model(self.target[GRIPPER_JOINT])

    def advance(self, seconds: float, on_tick: TickFn) -> None:
        """Send the current target and read the arm every control tick, in real time."""
        end = time.perf_counter() + seconds
        next_tick = time.perf_counter()
        while next_tick < end:
            if self.allow_motion:
                self.arm.send_action({f"{m}.pos": v for m, v in self.target.items()})
            self._read()
            on_tick(self.time)
            next_tick += self.control_dt
            time.sleep(max(0.0, next_tick - time.perf_counter()))

    @property
    def time(self) -> float:
        return time.perf_counter() - self.t0

    def images(self) -> dict[str, np.ndarray]:
        if time.perf_counter() - self.obs_time > self.control_dt:
            self._read()  # between moves: grab fresh frames (inside advance() they are current)
        return {name: np.asarray(self.obs[name]) for name in self.camera_names}

    def reset(self, seed: int) -> RealEpisode:
        # Nothing to randomise and no automatic motion: a human sets up the scene.
        self._read()
        self.target = self._measured_lerobot()
        return RealEpisode(seed=seed, task=self.task)

    def lerobot_state(self) -> np.ndarray:
        m = self._measured_lerobot()
        return np.array([m[j] for j in ARM_JOINTS + [GRIPPER_JOINT]], dtype=np.float32)

    def lerobot_action(self) -> np.ndarray:
        return np.array([self.target[j] for j in ARM_JOINTS + [GRIPPER_JOINT]], dtype=np.float32)

    def close(self) -> None:
        self.arm.disconnect()  # disables torque (disable_torque_on_disconnect=True)
