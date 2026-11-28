"""Per-episode logging: every API call, every refusal, and camera frames.

Layout (one folder per episode, i.e. per reset):
    runs/2026-11-28_001/
        episode.json          seed and start time
        log.jsonl             one JSON object per API call (and refusal)
        frames/0003_top.png   camera frames, prefixed with the step number
        frames/0003_wrist.png
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image


class RunLogger:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.dir: Path | None = None
        self.step = 0

    def new_episode(self, meta: dict) -> Path:
        """Create the next free runs/<date>_NNN folder and start logging there."""
        date = datetime.now().strftime("%Y-%m-%d")
        n = 1
        while (self.root / f"{date}_{n:03d}").exists():
            n += 1
        self.dir = self.root / f"{date}_{n:03d}"
        (self.dir / "frames").mkdir(parents=True)
        self.step = 0
        meta = {"started": datetime.now().isoformat(timespec="seconds"), **meta}
        (self.dir / "episode.json").write_text(json.dumps(meta, indent=2))
        return self.dir

    def save_frames(self, images: dict[str, np.ndarray]) -> dict[str, str]:
        """Save camera images for the current step; return their absolute paths."""
        paths = {}
        for cam, img in images.items():
            path = self.dir / "frames" / f"{self.step:04d}_{cam}.png"
            Image.fromarray(img).save(path)
            paths[cam] = str(path.resolve())
        return paths

    def log_call(self, call: str, args, ok: bool, result=None, reason: str | None = None) -> None:
        entry = {
            "t": datetime.now().isoformat(timespec="milliseconds"),
            "step": self.step,
            "call": call,
            "args": args,
            "ok": ok,
        }
        if reason is not None:
            entry["reason"] = reason
        if result is not None:
            entry["result"] = result
        with open(self.dir / "log.jsonl", "a") as f:
            f.write(json.dumps(entry) + "\n")
        self.step += 1
