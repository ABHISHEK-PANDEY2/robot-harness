"""Record episodes as a LeRobot dataset (trainable with ACT / SmolVLA as-is).

Frames are recorded at 30 Hz of simulated time, only while the arm is moving
(inside move()), never while the agent is thinking. Each frame holds:
    observation.images.top / .wrist   640x480 RGB (stored as MP4 video)
    observation.state                 measured joint positions
    action                            commanded joint targets sent to the servos
    next.done / next.success          True on the last frame of an episode / if it succeeded

Units and names match LeRobot's real SO-101 follower (`so101_follower`,
use_degrees=True): arm joints in degrees with 0 at mid-range, gripper 0..100.
That way sim and real episodes can later be mixed in one training set.

Every episode is kept, failures included. Episode labels (task, seed, success,
scene parameters) also go to meta/episode_labels.jsonl for easy filtering.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from server.scene import ARM_JOINTS, GRIPPER_JOINT, IMAGE_H, IMAGE_W, SceneParams

FPS = 30
REPO_ID = "local/so101_sim_cube_in_box"
MOTOR_NAMES = [f"{j}.pos" for j in ARM_JOINTS + [GRIPPER_JOINT]]

FEATURES = {
    "observation.images.top": {"dtype": "video", "shape": (IMAGE_H, IMAGE_W, 3),
                               "names": ["height", "width", "channels"]},
    "observation.images.wrist": {"dtype": "video", "shape": (IMAGE_H, IMAGE_W, 3),
                                 "names": ["height", "width", "channels"]},
    "observation.state": {"dtype": "float32", "shape": (6,), "names": MOTOR_NAMES},
    "action": {"dtype": "float32", "shape": (6,), "names": MOTOR_NAMES},
    "next.done": {"dtype": "bool", "shape": (1,), "names": None},
    "next.success": {"dtype": "bool", "shape": (1,), "names": None},
}


def to_lerobot_units(q_arm_rad: np.ndarray, gripper_rad: float, gripper_range: tuple) -> np.ndarray:
    """Sim joint angles (rad) -> SO-101 LeRobot convention (deg, gripper 0..100)."""
    lo, hi = gripper_range
    gripper = 100.0 * (gripper_rad - lo) / (hi - lo)
    return np.array([*np.rad2deg(q_arm_rad), np.clip(gripper, 0, 100)], dtype=np.float32)


class EpisodeRecorder:
    def __init__(self, root: Path):
        # Imported here so the rest of the server doesn't need torch at import time.
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        self.root = Path(root)
        # We only encode here (PyAV). Naming the decoder stops LeRobot from probing
        # torchcodec, which loads a second, system ffmpeg next to PyAV's bundled one
        # (macOS warns "Class AVFFrameReceiver is implemented in both ...").
        kw = {"root": self.root, "video_backend": "pyav"}
        if (self.root / "meta" / "info.json").exists():
            self.ds = LeRobotDataset.resume(REPO_ID, **kw)
        else:
            self.ds = LeRobotDataset.create(REPO_ID, fps=FPS, features=FEATURES, robot_type="so101_follower",
                                            use_videos=True, **kw)
        self.params: SceneParams | None = None
        self.num_frames = 0

    def start_episode(self, params: SceneParams) -> None:
        self.params = params
        self.num_frames = 0

    def add_frame(self, images: dict[str, np.ndarray], state: np.ndarray, action: np.ndarray) -> None:
        self.ds.add_frame({
            "observation.images.top": images["top"],
            "observation.images.wrist": images["wrist"],
            "observation.state": state,
            "action": action,
            "next.done": np.array([False]),
            "next.success": np.array([False]),
            "task": self.params.task,
        })
        self.num_frames += 1

    def end_episode(self, success: bool, failure_cause: str | None = None) -> dict | None:
        """Label and save the current episode. Returns its labels, or None if it had no frames.

        failure_cause: optional free-text tag for failed episodes, e.g. "sim_physics",
        "agent_error", "interrupted". Editable later in meta/episode_labels.jsonl.
        """
        if self.params is None or self.num_frames == 0:
            return None  # the arm never moved: nothing to save
        # The success outcome is only known now, so set it on the buffered last frame.
        buf = self.ds.writer.episode_buffer
        buf["next.done"][-1] = np.array([True])
        buf["next.success"][-1] = np.array([success])
        episode_index = int(buf["episode_index"])
        self.ds.save_episode()

        labels = {"episode_index": episode_index, "seed": self.params.seed, "task": self.params.task,
                  "success": bool(success), "failure_cause": None if success else failure_cause,
                  "num_frames": self.num_frames,
                  "scene": self.params.to_dict()}
        with open(self.root / "meta" / "episode_labels.jsonl", "a") as f:
            f.write(json.dumps(labels) + "\n")
        self.params, self.num_frames = None, 0
        return labels

    def close(self) -> None:
        self.ds.finalize()
