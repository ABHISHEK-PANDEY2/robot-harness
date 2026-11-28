"""MuJoCo scene: SO-101 arm on a table with a cube, an open box and two cameras.

The robot model is MuJoCo Menagerie's `robotstudio_so101`, vendored unmodified in
third_party/menagerie_robotstudio_so101. It is derived from TheRobotStudio's
SO-101 MJCF and adds primitive collision geometry and tuned contacts for the
gripper. Everything else (table, objects, cameras, lights) is added with MjSpec,
so the vendored file never needs editing.

Every reset(seed) draws a fresh SceneParams (object sizes, positions, colours,
lighting, small camera offsets) and recompiles the model, so recorded data is
varied. The same seed always gives the same scene.

World frame (also the frame the agent works in):
    origin  = centre of the robot base, on the table surface
    +x      = straight ahead of the arm (its zero-pose pointing direction)
    +y      = to the arm's left
    +z      = up
    units   = metres, radians
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ROBOT_XML = ROOT / "third_party/menagerie_robotstudio_so101/so101.xml"

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
GRIPPER_JOINT = "gripper"
TCP_SITE = "gripperframe"  # tool centre point defined by the robot model

IMAGE_W, IMAGE_H = 640, 480
CAMERAS = ["top", "wrist"]

BOX_WALL = 0.005                  # 5 mm walls

# Cube contact settings: stiffer than MuJoCo's defaults so it isn't penetrated
# when resting or pushed. (Gripper contacts use Menagerie's own tuned values,
# which win because its gripper geoms have priority=1.)
GRASP_SOLREF = [0.004, 1.0]       # time constant = 2 x timestep, critically damped
GRASP_SOLIMP = [0.95, 0.99, 0.001, 0.5, 2.0]

# Joint configuration the arm returns to on reset (radians): TCP held ~19 cm
# above the table, pointing down-forward, clear of the objects.
HOME_QPOS = {
    "shoulder_pan": 0.0,
    "shoulder_lift": -1.2,
    "elbow_flex": 0.4,
    "wrist_flex": 1.4,
    "wrist_roll": 0.0,
    "gripper": 0.0,
}

# Named colours, so task text and object labels can say "the green cube".
COLORS = {
    "red": [0.85, 0.15, 0.15], "green": [0.15, 0.65, 0.2], "blue": [0.2, 0.35, 0.85],
    "yellow": [0.95, 0.85, 0.15], "orange": [0.95, 0.5, 0.1], "purple": [0.55, 0.25, 0.75],
    "white": [0.92, 0.92, 0.92], "black": [0.08, 0.08, 0.08],
}

# Nominal camera poses; reset() adds small offsets to mimic re-mounting a real camera.
TOP_CAM_POS = np.array([0.18, 0.0, 0.70])
# Wrist camera pose in the `gripper` link frame (measured from the previous model).
WRIST_CAM_POS = np.array([0.0025, 0.06157, -0.01877])
WRIST_CAM_QUAT = [0.97616, -0.21706, 0.0, 0.0]


@dataclass
class SceneParams:
    """Everything that varies between episodes. Logged with each episode."""
    seed: int
    cube_half: float              # half edge length, metres
    cube_xy: list
    cube_yaw: float               # radians
    cube_color: str
    box_inner_half: float         # half inner width, metres
    box_height: float
    box_xy: list
    box_color: str
    light_intensity: float        # scale on the key light
    light_dir: list
    top_cam_offset: list          # metres
    top_cam_tilt: list            # radians, small rotations about x and y
    wrist_cam_offset: list
    wrist_cam_tilt: list

    @property
    def cube_name(self) -> str:
        return f"{self.cube_color} cube"

    @property
    def box_name(self) -> str:
        return f"{self.box_color} box"

    @property
    def task(self) -> str:
        return f"put the {self.cube_name} in the {self.box_name}"

    def to_dict(self) -> dict:
        return {**asdict(self), "task": self.task}


def sample_params(seed: int) -> SceneParams:
    """Draw a random but reproducible scene configuration."""
    rng = np.random.default_rng(seed)
    cube_color, box_color = rng.choice(list(COLORS), size=2, replace=False)
    u = rng.uniform
    return SceneParams(
        seed=seed,
        cube_half=float(u(0.0125, 0.0175)),                     # 2.5 - 3.5 cm cube
        cube_xy=[float(u(0.19, 0.25)), float(u(0.05, 0.11))],
        cube_yaw=float(u(-np.pi / 4, np.pi / 4)),
        cube_color=str(cube_color),
        box_inner_half=float(u(0.040, 0.050)),                  # 8 - 10 cm inside
        box_height=float(u(0.035, 0.045)),
        box_xy=[float(u(0.17, 0.23)), float(u(-0.15, -0.09))],
        box_color=str(box_color),
        light_intensity=float(u(0.45, 0.8)),
        light_dir=[float(u(-0.4, 0.0)), float(u(-0.4, 0.0)), -1.0],
        top_cam_offset=[float(v) for v in u(-0.01, 0.01, 3)],   # +/- 1 cm
        top_cam_tilt=[float(v) for v in u(-0.03, 0.03, 2)],     # +/- ~1.7 deg
        wrist_cam_offset=[float(v) for v in u(-0.002, 0.002, 3)],
        wrist_cam_tilt=[float(v) for v in u(-0.03, 0.03, 2)],
    )


def _tilt_quat(base_quat, tilt_xy) -> list:
    """Compose a base orientation with small rotations about the local x and y axes."""
    q = np.array(base_quat, float)
    for axis, angle in zip(([1, 0, 0], [0, 1, 0]), tilt_xy):
        dq = np.zeros(4)
        mujoco.mju_axisAngle2Quat(dq, np.array(axis, float), angle)
        mujoco.mju_mulQuat(q, q.copy(), dq)
    return q.tolist()


def _add_table(world: mujoco.MjsBody) -> None:
    """Wooden table top whose upper surface is at z = 0, plus a floor below it."""
    world.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.45, 0.45, 0.02],
                   pos=[0.15, 0.0, -0.02], rgba=[0.62, 0.50, 0.38, 1.0],
                   friction=[1.0, 0.005, 0.0001])
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05],
                   pos=[0, 0, -0.75], rgba=[0.25, 0.25, 0.28, 1.0])


def _add_cube(world: mujoco.MjsBody, p: SceneParams) -> None:
    """Free-floating cube. High friction so a two-finger grasp can hold it."""
    body = world.add_body(name="cube", pos=[*p.cube_xy, p.cube_half],
                          quat=[np.cos(p.cube_yaw / 2), 0, 0, np.sin(p.cube_yaw / 2)])
    body.add_freejoint(name="cube_joint")
    body.add_geom(name="cube", type=mujoco.mjtGeom.mjGEOM_BOX, size=[p.cube_half] * 3,
                  rgba=[*COLORS[p.cube_color], 1.0], mass=0.02,
                  friction=[1.5, 0.01, 0.001], condim=4, solref=GRASP_SOLREF, solimp=GRASP_SOLIMP)


def _add_box(world: mujoco.MjsBody, p: SceneParams) -> None:
    """Static open-top box built from a floor plate and four walls."""
    body = world.add_body(name="box", pos=[*p.box_xy, 0.0])
    rgba = [*COLORS[p.box_color], 1.0]
    inner, h = p.box_inner_half, p.box_height
    outer = inner + BOX_WALL
    body.add_geom(name="box_floor", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[outer, outer, BOX_WALL / 2], pos=[0, 0, BOX_WALL / 2], rgba=rgba)
    for name, pos, size in [
        ("box_wall_px", [+inner + BOX_WALL / 2, 0, h / 2], [BOX_WALL / 2, outer, h / 2]),
        ("box_wall_nx", [-inner - BOX_WALL / 2, 0, h / 2], [BOX_WALL / 2, outer, h / 2]),
        ("box_wall_py", [0, +inner + BOX_WALL / 2, h / 2], [inner, BOX_WALL / 2, h / 2]),
        ("box_wall_ny", [0, -inner - BOX_WALL / 2, h / 2], [inner, BOX_WALL / 2, h / 2]),
    ]:
        body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=size, pos=pos, rgba=rgba)


def _replace_wrist_camera_mount(spec: mujoco.MjSpec) -> None:
    """Remove Menagerie's camera mount; our wrist camera sits where it was before.

    Menagerie ships a different camera mount (mesh, PCB, lens, wrist_cam). We keep
    the camera pose we used on TheRobotStudio's camera-module model instead, so
    the wrist images stay comparable with earlier episodes.
    """
    spec.delete(spec.body("camera_mount"))


def _add_cameras(spec: mujoco.MjSpec, p: SceneParams) -> None:
    """Two 640x480 cameras matching the real rig. MuJoCo cameras look along -z, +y is image-up."""
    # Overhead camera looking straight down. Base orientation: image-right = -y,
    # image-up = +x, so "forward" from the robot is the top of the image.
    top_base = np.zeros(4)
    mujoco.mju_mat2Quat(top_base, np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float).flatten())
    spec.worldbody.add_camera(name="top", pos=(TOP_CAM_POS + p.top_cam_offset).tolist(),
                              quat=_tilt_quat(top_base, p.top_cam_tilt), fovy=50)

    # Wrist camera on the gripper link, at exactly the pose it had on the
    # TheRobotStudio camera-module model (that link's frame is identical in both
    # models). It looks along the jaws with image-up pointing away from them.
    spec.body("gripper").add_camera(
        name="wrist", pos=(WRIST_CAM_POS + p.wrist_cam_offset).tolist(),
        quat=_tilt_quat(WRIST_CAM_QUAT, p.wrist_cam_tilt), fovy=75)


def build_model(p: SceneParams) -> mujoco.MjModel:
    """Compile the full scene for one set of parameters."""
    spec = mujoco.MjSpec.from_file(str(ROBOT_XML))
    # Menagerie sets implicitfast, elliptic friction cones and impratio=10 (so a
    # held cube doesn't creep out of the grip). We only shorten the timestep from
    # 5 ms to 2 ms for finer 30 Hz recording and control.
    spec.option.timestep = 0.002
    spec.visual.global_.offwidth = IMAGE_W
    spec.visual.global_.offheight = IMAGE_H
    # Soft headlight so every camera stays readable without washing out.
    spec.visual.headlight.ambient = [0.25, 0.25, 0.25]
    spec.visual.headlight.diffuse = [0.25, 0.25, 0.25]
    spec.visual.headlight.specular = [0.0, 0.0, 0.0]

    world = spec.worldbody
    k = p.light_intensity
    world.add_light(name="key", pos=[0.4, 0.4, 1.5], dir=p.light_dir, diffuse=[k, k, k],
                    specular=[0.1, 0.1, 0.1], castshadow=True)
    world.add_light(name="fill", pos=[-0.5, -0.4, 1.2], dir=[0.4, 0.3, -1],
                    diffuse=[0.2, 0.2, 0.2], specular=[0, 0, 0], castshadow=False)
    _replace_wrist_camera_mount(spec)
    _add_table(world)
    _add_cube(world, p)
    _add_box(world, p)
    _add_cameras(spec, p)
    return spec.compile()


class Scene:
    """Owns the MuJoCo model/data/renderer for the current episode."""

    def __init__(self, seed: int = 0):
        self.model = None
        self.renderer = None
        self.reset(seed)

    # ------------------------------------------------------------------ reset
    def reset(self, seed: int = 0) -> SceneParams:
        """Rebuild the scene from freshly sampled parameters and put the arm at home."""
        self.params = sample_params(seed)
        self.model = build_model(self.params)
        self.data = mujoco.MjData(self.model)
        if self.renderer is not None:
            self.renderer.close()
        self.renderer = mujoco.Renderer(self.model, IMAGE_H, IMAGE_W)

        for name, q in HOME_QPOS.items():
            self.data.joint(name).qpos[0] = q
            self.data.actuator(name).ctrl[0] = q  # position servos hold the home pose
        mujoco.mj_forward(self.model, self.data)
        for _ in range(100):  # let the cube settle onto the table
            mujoco.mj_step(self.model, self.data)
        return self.params

    # ----------------------------------------------------------------- render
    def render(self, camera: str) -> np.ndarray:
        """RGB image (H, W, 3) uint8 from the named camera."""
        self.renderer.update_scene(self.data, camera=camera)
        return self.renderer.render().copy()

    def render_depth(self, camera: str) -> np.ndarray:
        """Depth image (H, W) float32 in metres from the named camera."""
        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(self.data, camera=camera)
        depth = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()
        return depth

    def render_segmentation(self, camera: str) -> np.ndarray:
        """Per-pixel geom id (H, W) int32; -1 where nothing is hit."""
        self.renderer.enable_segmentation_rendering()
        self.renderer.update_scene(self.data, camera=camera)
        seg = self.renderer.render()[:, :, 0].copy()  # channel 0 = object id
        self.renderer.disable_segmentation_rendering()
        return seg
