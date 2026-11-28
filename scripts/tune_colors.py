"""Set up config/objects.json (what objects() looks for) from the real top camera.

1. Find colour blobs and number them:
       python scripts/tune_colors.py --cam 1
   Look at renders/object_candidates.png: every saturated blob has a number.

2. Name the ones that are objects, with their height and footprint side (metres):
       python scripts/tune_colors.py --cam 1 --object 2 "red cube" 0.03 0.03 \\
                                             --object 5 "blue box" 0.04 0.10
   The HSV range of each object is measured from its own pixels and written to
   config/objects.json. Re-run after changing the lighting.

--image PATH uses a saved RGB image instead of the camera.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from server.color_perception import OBJECTS_FILE  # noqa: E402

MIN_SATURATION = 90   # blobs less saturated than this are ignored (table, shadows, grey parts)
MIN_PIXELS = 80


def grab_frame(cam: int) -> np.ndarray:
    cap = cv2.VideoCapture(cam)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    for _ in range(10):  # let auto-exposure settle
        ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"cannot read camera {cam}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def circular_median_hue(h: np.ndarray) -> int:
    """Hue is circular (0 and 179 are both red): average on the circle."""
    ang = h.astype(float) * 2 * np.pi / 180
    return int(round(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()) * 180 / (2 * np.pi))) % 180


def candidates(rgb: np.ndarray):
    """Saturated connected blobs: (hsv image, label image, [(id, pixel count, centre uv, hue)])."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    # The background (table) fills most of the view: its hue and saturation are the image median.
    # Keep pixels that differ from it in hue, or are much more saturated (orange cube on wood).
    h_bg, s_bg = circular_median_hue(hsv[..., 0].ravel()), np.median(hsv[..., 1])
    dh = np.abs((hsv[..., 0].astype(int) - h_bg + 90) % 180 - 90)
    distinct = (dh > 12) | (hsv[..., 1] > s_bg + 70)
    mask = ((hsv[..., 1] >= MIN_SATURATION) & (hsv[..., 2] >= 40) & distinct).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask)
    found = [(k, int(stats[k, cv2.CC_STAT_AREA]), cents[k].astype(int), circular_median_hue(hsv[labels == k, 0]))
             for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] >= MIN_PIXELS]
    return hsv, labels, found


def hsv_range(hsv_pixels: np.ndarray) -> tuple[list, list]:
    """Range covering an object's own pixels, with some slack for lighting changes."""
    h0 = circular_median_hue(hsv_pixels[:, 0])
    dh = (hsv_pixels[:, 0].astype(int) - h0 + 90) % 180 - 90       # signed hue distance
    half = int(np.clip(np.percentile(np.abs(dh), 95) + 4, 6, 20))
    s_lo = int(max(MIN_SATURATION - 20, np.percentile(hsv_pixels[:, 1], 5) - 25))
    v_lo = int(max(30, np.percentile(hsv_pixels[:, 2], 5) - 40))
    return [(h0 - half) % 180, s_lo, v_lo], [(h0 + half) % 180, 255, 255]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cam", type=int, default=1)
    p.add_argument("--image", type=Path, help="use a saved RGB image instead of the camera")
    p.add_argument("--object", nargs=4, action="append", metavar=("ID", "NAME", "HEIGHT", "SIZE"),
                   help="blob number, name, height (m), footprint side (m)")
    args = p.parse_args()

    rgb = (cv2.cvtColor(cv2.imread(str(args.image)), cv2.COLOR_BGR2RGB) if args.image
           else grab_frame(args.cam))
    hsv, labels, found = candidates(rgb)

    out = rgb.copy()
    for k, px, (u, v), hue in found:
        contours = cv2.findContours((labels == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(out, contours, -1, (255, 0, 255), 1)
        cv2.putText(out, str(k), (int(u) - 6, int(v) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    path = ROOT / "renders" / "object_candidates.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    print(f"candidates -> {path}")
    for k, px, uv, hue in found:
        print(f"  #{k}: {px} px at {uv.tolist()}, hue {hue}")

    if not args.object:
        print("\nname the objects with --object ID NAME HEIGHT SIZE (see the docstring)")
        return
    specs = []
    for blob_id, name, height, size in args.object:
        pixels = hsv[labels == int(blob_id)]
        if len(pixels) == 0:
            raise SystemExit(f"no blob #{blob_id}")
        lo, hi = hsv_range(pixels)
        specs.append({"name": name, "hsv_lo": lo, "hsv_hi": hi, "height": float(height), "size": float(size),
                      "min_pixels": 60})
        print(f"  {name}: hsv {lo} .. {hi}")
    OBJECTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    OBJECTS_FILE.write_text(json.dumps(specs, indent=2) + "\n")
    print(f"saved {OBJECTS_FILE}")


if __name__ == "__main__":
    main()
