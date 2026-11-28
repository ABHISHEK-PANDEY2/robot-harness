"""objects() for the real arm: colour detection in the fixed top camera.

Each known object is a colour range (HSV) plus its height. For every object:
  1. threshold the top image, keep the largest blob
  2. back-project the blob's outline onto the horizontal plane at the object's
     height (the top face, for an object seen from above), using the camera's
     calibration: intrinsics + its pose in the robot frame
  3. fit the smallest rectangle around that footprint: centroid, size, yaw

Pixels covered by the robot itself are ignored first: its silhouette is rendered
from the measured joint angles and the camera calibration (RobotMask), so an
object the same colour as the arm is not confused with it.

The output has exactly the same fields as the sim detector (server/perception.py),
so the agent can't tell the two apart.

Calibration lives in config/top_camera.json (scripts/calibrate_top_camera.py);
the object list in config/objects.json. Both are plain JSON, edited by hand if needed.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import cv2
import mujoco
import numpy as np

from server.perception import Perception, min_area_rect
from server.scene import ARM_JOINTS, GRIPPER_JOINT, ROBOT_XML, ROOT

CAMERA_FILE = ROOT / "config" / "top_camera.json"
OBJECTS_FILE = ROOT / "config" / "objects.json"


@dataclass
class CameraCalib:
    """Pinhole camera with distortion, and its pose: p_cam = R @ p_robot + t (OpenCV axes)."""
    K: list           # 3x3 intrinsics
    dist: list        # OpenCV distortion coefficients (k1, k2, p1, p2, k3)
    R: list           # 3x3 rotation robot -> camera
    t: list           # translation robot -> camera, metres
    width: int
    height: int

    @classmethod
    def load(cls, path: Path = CAMERA_FILE) -> "CameraCalib":
        return cls(**json.loads(Path(path).read_text()))

    def save(self, path: Path = CAMERA_FILE) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def from_mujoco(cls, model, data, camera: str, width: int, height: int) -> "CameraCalib":
        """Exact calibration of a simulated camera (for testing this module in sim)."""
        cid = model.camera(camera).id
        f = (height / 2) / np.tan(np.deg2rad(model.cam_fovy[cid]) / 2)
        K = [[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]]
        # MuJoCo cameras look along -z with +y up; OpenCV looks along +z with +y down.
        R_world_cam = data.cam_xmat[cid].reshape(3, 3) @ np.diag([1, -1, -1])
        R = R_world_cam.T
        t = -R @ data.cam_xpos[cid]
        return cls(K, [0.0] * 5, R.tolist(), t.tolist(), width, height)

    def pixels_to_plane(self, uv: np.ndarray, z: float) -> np.ndarray:
        """Robot-frame points where the rays through pixels (N, 2) meet the plane at height z."""
        K, R, t = np.array(self.K), np.array(self.R), np.array(self.t)
        norm = cv2.undistortPoints(uv.reshape(-1, 1, 2).astype(np.float64), K, np.array(self.dist))
        rays = np.concatenate([norm.reshape(-1, 2), np.ones((len(uv), 1))], axis=1) @ R  # robot frame
        origin = -R.T @ t                                                                # camera centre
        s = (z - origin[2]) / rays[:, 2]
        return origin + s[:, None] * rays

    def project(self, xyz: np.ndarray) -> np.ndarray:
        """Robot-frame points (N, 3) -> pixels (N, 2). Handy for drawing overlays."""
        rvec, _ = cv2.Rodrigues(np.array(self.R))
        uv, _ = cv2.projectPoints(np.asarray(xyz, float), rvec, np.array(self.t, float),
                                  np.array(self.K), np.array(self.dist))
        return uv.reshape(-1, 2)


@dataclass
class ObjectSpec:
    """A known object: name, HSV range (OpenCV scale: H 0..179, S and V 0..255), height in metres.

    If hsv_lo[0] > hsv_hi[0] the hue range wraps around 0 (reds).
    size: expected footprint side length (m), optional. Blobs whose measured footprint
    is far from it (a patch of table, a shadow, a stray reflection) are skipped.
    """
    name: str
    hsv_lo: list
    hsv_hi: list
    height: float
    size: float | None = None
    min_pixels: int = 60

    def plausible(self, ext: np.ndarray) -> bool:
        return self.size is None or (ext.max() < 1.6 * self.size and ext.min() > 0.4 * self.size)

    @staticmethod
    def load_all(path: Path = OBJECTS_FILE) -> list["ObjectSpec"]:
        return [ObjectSpec(**o) for o in json.loads(Path(path).read_text())]

    def mask(self, hsv: np.ndarray) -> np.ndarray:
        lo, hi = np.array(self.hsv_lo), np.array(self.hsv_hi)
        if lo[0] <= hi[0]:
            m = cv2.inRange(hsv, lo, hi)
        else:  # hue wraps: [lo_h, 179] or [0, hi_h]
            m = cv2.inRange(hsv, lo, np.array([179, *hi[1:]])) | cv2.inRange(hsv, np.array([0, *lo[1:]]), hi)
        return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


class RobotMask:
    """Where the arm itself appears in the top image, from joint angles + camera calibration.

    Renders the robot model alone through a virtual camera placed at the calibrated
    pose. Uses proprioception only, like a real robot's self-filter.
    """

    MARGIN_PX = 6  # grow the silhouette to cover calibration and joint-reading error

    def __init__(self, calib: CameraCalib, get_joints: Callable[[], np.ndarray]):
        self.get_joints = get_joints  # returns 6 model-radian angles: 5 arm joints + gripper
        spec = mujoco.MjSpec.from_file(str(ROBOT_XML))
        R, t = np.array(calib.R), np.array(calib.t)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, (R.T @ np.diag([1, -1, -1])).flatten())  # OpenCV -> MuJoCo camera axes
        fy, cy = calib.K[1][1], calib.K[1][2]
        spec.worldbody.add_camera(name="calib_top", pos=(-R.T @ t).tolist(), quat=quat.tolist(),
                                  fovy=float(np.rad2deg(2 * np.arctan(cy / fy))))
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.qadr = [self.model.joint(j).qposadr[0] for j in ARM_JOINTS + [GRIPPER_JOINT]]
        self.renderer = mujoco.Renderer(self.model, calib.height, calib.width)
        self.renderer.enable_segmentation_rendering()

    def __call__(self) -> np.ndarray:
        self.data.qpos[self.qadr] = self.get_joints()
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera="calib_top")
        robot = (self.renderer.render()[..., 0] >= 0).astype(np.uint8)
        k = 2 * self.MARGIN_PX + 1
        return cv2.dilate(robot, np.ones((k, k), np.uint8)).astype(bool)


class ColorPerception(Perception):
    def __init__(self, get_image: Callable[[], np.ndarray], calib: CameraCalib, specs: list[ObjectSpec],
                 robot_mask: Callable[[], np.ndarray] | None = None):
        self.get_image = get_image    # returns the current top-camera RGB image
        self.calib = calib
        self.specs = specs
        self.robot_mask = robot_mask  # returns a bool image, True where the arm is

    def detect(self) -> list[dict]:
        hsv = cv2.cvtColor(self.get_image(), cv2.COLOR_RGB2HSV)
        not_robot = None if self.robot_mask is None else ~self.robot_mask()
        objects = []
        for spec in self.specs:
            mask = spec.mask(hsv)
            if not_robot is not None:
                mask = mask & not_robot.astype(np.uint8) * 255
            n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
            # Largest blob first; take the first one whose real-world size is plausible.
            for k in 1 + np.argsort(-stats[1:, cv2.CC_STAT_AREA]):
                pixels = int(stats[k, cv2.CC_STAT_AREA])
                if pixels < spec.min_pixels:
                    break  # the rest are smaller still: not visible, or occluded by the arm
                blob = (labels == k).astype(np.uint8)
                contour = max(cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
                # Contour points are pixel indices; +0.5 moves them to pixel centres.
                footprint = self.calib.pixels_to_plane(contour.reshape(-1, 2) + 0.5, spec.height)[:, :2]
                yaw, ext = min_area_rect(footprint)
                if spec.plausible(ext):
                    break
            else:
                continue  # no blob at all
            if pixels < spec.min_pixels or not spec.plausible(ext):
                continue
            a = np.deg2rad(yaw)
            axes = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
            p = footprint @ axes.T
            center = ((p.min(0) + p.max(0)) / 2) @ axes  # rectangle centre, back in robot xy
            v, u = np.nonzero(blob)
            objects.append({
                "id": len(objects),
                "name": spec.name,
                "centroid": [round(float(center[0]), 4), round(float(center[1]), 4), round(spec.height / 2, 4)],
                "size": [round(float(ext[0]), 4), round(float(ext[1]), 4), round(spec.height, 4)],
                "yaw_deg": yaw,
                "top_z": round(spec.height, 4),
                "pixel_center": [int(u.mean()), int(v.mean())],
                "pixels": pixels,
            })
        return objects
