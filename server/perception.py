"""Object perception behind a swappable interface.

`Perception.detect()` returns the objects seen by the top camera. The sim
implementation uses MuJoCo's segmentation + depth renders as a stand-in for a
real detector + depth estimate. It only uses what the camera can see: objects
hidden behind the arm are missing, and only visible surfaces count.

Each object:
    id            index in this list (not stable between calls)
    name          label, e.g. "red cube"
    centroid      [x, y, z] metres; z assumes the object rests on the table
    size          [dx, dy, dz] metres; dx, dy along the object's own axes (see yaw_deg)
    yaw_deg       rotation of the object's footprint about z, in [0, 90)
    top_z         height of the highest visible surface, metres
    pixel_center  [u, v] in the top image
    pixels        visible pixel count
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from server.scene import IMAGE_H, Scene

MIN_PIXELS = 20  # ignore slivers


class Perception(ABC):
    @abstractmethod
    def detect(self) -> list[dict]:
        ...


def min_area_rect(xy: np.ndarray) -> tuple[float, np.ndarray]:
    """Yaw (deg, in [0, 90)) and side lengths of the smallest rectangle around 2D points."""
    best_area, best_yaw, best_ext = np.inf, 0.0, np.zeros(2)
    for deg in range(90):
        a = np.deg2rad(deg)
        axes = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        p = xy @ axes.T  # coordinates along the rotated axes
        ext = p.max(0) - p.min(0)
        if ext[0] * ext[1] < best_area:
            best_area, best_yaw, best_ext = ext[0] * ext[1], float(deg), ext
    return best_yaw, best_ext


class SimSegmentationPerception(Perception):
    """Detect objects from the top camera's segmentation and depth renders."""

    CAMERA = "top"

    def __init__(self, scene: Scene):
        self.scene = scene  # the model is rebuilt on every reset, so read it per call

    def detect(self) -> list[dict]:
        m, d, params = self.scene.model, self.scene.data, self.scene.params
        # Labels a detector would output (e.g. "green cube"), keyed by body.
        # Only these bodies count as objects; the robot, table and floor never do.
        labels = {m.body("cube").id: params.cube_name, m.body("box").id: params.box_name}

        seg = self.scene.render_segmentation(self.CAMERA)
        depth = self.scene.render_depth(self.CAMERA)
        body_of_pixel = np.where(seg >= 0, m.geom_bodyid[np.clip(seg, 0, None)], -1)

        H, W = depth.shape
        cam_id = m.camera(self.CAMERA).id
        f = (IMAGE_H / 2) / np.tan(np.deg2rad(m.cam_fovy[cam_id]) / 2)  # focal length, px
        cam_pos = d.cam_xpos[cam_id]
        cam_mat = d.cam_xmat[cam_id].reshape(3, 3)

        objects = []
        for body_id, label in labels.items():
            v, u = np.nonzero(body_of_pixel == body_id)
            if len(u) < MIN_PIXELS:
                continue  # not visible, e.g. occluded by the arm
            z = depth[v, u]
            # Pinhole back-projection. MuJoCo cameras look along -z with +y up.
            pts_cam = np.stack([(u + 0.5 - W / 2) / f * z,
                                -(v + 0.5 - H / 2) / f * z,
                                -z], axis=1)
            pts = pts_cam @ cam_mat.T + cam_pos

            top_z = float(np.percentile(pts[:, 2], 95))
            yaw, ext = min_area_rect(pts[:, :2])
            center = (pts[:, :2].min(0) + pts[:, :2].max(0)) / 2
            objects.append({
                "id": len(objects),
                "name": label,
                "centroid": [round(float(center[0]), 4), round(float(center[1]), 4), round(top_z / 2, 4)],
                "size": [round(float(ext[0]), 4), round(float(ext[1]), 4), round(top_z, 4)],
                "yaw_deg": yaw,
                "top_z": round(top_z, 4),
                "pixel_center": [int(u.mean()), int(v.mean())],
                "pixels": int(len(u)),
            })
        return objects
