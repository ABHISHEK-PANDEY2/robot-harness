"""Render both cameras for a few seeds and save PNGs, to sanity-check the scene.

Usage:
    python scripts/render_cameras.py [--seeds 0 1 2] [--out renders/]
"""

import argparse
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from server.scene import CAMERAS, Scene  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", type=Path, default=Path("renders"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    scene = Scene()
    for seed in args.seeds:
        scene.reset(seed)
        for cam in CAMERAS:
            path = args.out / f"seed{seed}_{cam}.png"
            Image.fromarray(scene.render(cam)).save(path)
            print("saved", path)


if __name__ == "__main__":
    main()
