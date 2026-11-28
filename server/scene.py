"""MuJoCo scene: SO-101 arm on a table with a cube, an open box and two cameras.

The robot model comes unmodified from TheRobotStudio's SO-ARM100 repo
(third_party/SO-ARM100/Simulation/SO101). Everything else (table, objects,
cameras, lights) is added programmatically with MjSpec, so the upstream file
never needs editing.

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
ROBOT_XML = ROOT / "third_party/SO-ARM100/Simulation/SO101/so101_new_calib_camera.xml"

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
GRIPPER_JOINT = "gripper"
TCP_SITE = "gripperframe"  # tool centre point defined by the upstream model

IMAGE_W, IMAGE_H = 640, 480
CAMERAS = ["top", "wrist"]

BOX_WALL = 0.005                  # 5 mm walls

# Contact settings for the finger pads and the cube: stiffer than MuJoCo's
# defaults so a 20 g cube is not penetrated when squeezed (see _fix_finger_collisions).
GRASP_SOLREF = [0.004, 1.0]       # time constant = 2 x timestep, critically damped
GRASP_SOLIMP = [0.95, 0.99, 0.001, 0.5, 2.0]
GRIPPER_TORQUE = 1.0              # N*m limit on the gripper servo (upstream: 3.35)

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
WRIST_CAM_POS = np.array([0.0, 0.0, 0.028])  # just in front of the modelled lens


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


def _fix_finger_collisions(spec: mujoco.MjSpec) -> None:
    """Replace the jaws' mesh collisions with box pads that match the real finger faces.

    MuJoCo collides meshes as convex hulls. The fixed finger is part of one big
    non-convex part (wrist_roll_follower), so its hull has a slanted face where
    the real finger is flat. Squeezing a cube between slanted faces pushes it
    down into the table and squirts it out sideways. Fitted boxes fix that.
    Pad sizes were measured from the finger mesh vertices.
    """
    pad = dict(type=mujoco.mjtGeom.mjGEOM_BOX, group=3, rgba=[0, 1, 0, 0.3],
               friction=[1.5, 0.01, 0.001], condim=4, solref=GRASP_SOLREF, solimp=GRASP_SOLIMP,
               priority=1)  # pad contact parameters win over the touching object's
    for body_name, mesh_name in [("gripper", "wrist_roll_follower_so101_v1"),
                                 ("moving_jaw_so101_v1", "moving_jaw_so101_v1")]:
        for geom in spec.body(body_name).geoms:
            if geom.meshname == mesh_name and geom.group == 3:
                geom.contype, geom.conaffinity = 0, 0  # keep for looks, stop colliding

    # Fixed finger, in the gripper link frame: tip at z=-0.104, inner face at x~-0.0085.
    spec.body("gripper").add_geom(name="fixed_finger_pad", size=[0.004, 0.0075, 0.0295],
                                  pos=[-0.0125, 0.0, -0.0745], **pad)
    # Squeezing a light cube with the full servo torque (~50 N at the fingertip)
    # lets soft contacts penetrate so far that the jaws close "through" it.
    # A gentler force limit (~15 N grip) plus stiff pad contacts keeps it solid.
    spec.actuator("gripper").forcerange = [-GRIPPER_TORQUE, GRIPPER_TORQUE]

    # Moving finger, in the jaw frame: the finger runs along -y; it closes along x.
    spec.body("moving_jaw_so101_v1").add_geom(name="moving_finger_pad", size=[0.0073, 0.0285, 0.007],
                                              pos=[-0.001, -0.0535, 0.019], **pad)


def _add_cameras(spec: mujoco.MjSpec, p: SceneParams) -> None:
    """Two 640x480 cameras matching the real rig. MuJoCo cameras look along -z, +y is image-up."""
    # Overhead camera looking straight down. Base orientation: image-right = -y,
    # image-up = +x, so "forward" from the robot is the top of the image.
    top_base = np.zeros(4)
    mujoco.mju_mat2Quat(top_base, np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float).flatten())
    spec.worldbody.add_camera(name="top", pos=(TOP_CAM_POS + p.top_cam_offset).tolist(),
                              quat=_tilt_quat(top_base, p.top_cam_tilt), fovy=50)

    # Wrist camera on the upstream camera-module body. The lens points along the
    # module's +z; rotating 180 deg about x makes the camera look along it with
    # image-up pointing away from the jaws.
    spec.body("wrist_camera").add_camera(
        name="wrist", pos=(WRIST_CAM_POS + p.wrist_cam_offset).tolist(),
        quat=_tilt_quat([0, 1, 0, 0], p.wrist_cam_tilt), fovy=75)


def build_model(p: SceneParams) -> mujoco.MjModel:
    """Compile the full scene for one set of parameters."""
    spec = mujoco.MjSpec.from_file(str(ROBOT_XML))
    spec.option.timestep = 0.002
    # Elliptic friction cones with a high impedance ratio make friction nearly
    # "hard", so a held cube doesn't creep out of the grip (the setting used by
    # MuJoCo Menagerie's SO-100/SO-101 models).
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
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
    _fix_finger_collisions(spec)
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
