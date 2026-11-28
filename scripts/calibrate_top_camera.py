"""Calibrate the fixed top camera to the robot frame with a printed ChArUco board.

1. Print the board:
       python scripts/calibrate_top_camera.py board
   Print renders/charuco_board.png at 100 % scale (no "fit to page"). Measure one
   square with a ruler; pass it as --square-mm below if it is not exactly 30 mm.

2. Intrinsics (lens): hold the board in view and tilt / move it around; frames are
   captured automatically once enough corners are seen.
       python scripts/calibrate_top_camera.py intrinsics --cam 1

3. Extrinsics (where the camera is): lay the board flat on the table, printed side
   up, with its top edge pointing along the robot's +x (forward) and its left edge
   along +y (the robot's left). Measure where the board's top-left corner is,
   from the centre of the robot base, in metres. Use 3-4 placements spread over
   the workspace (one --origin each; you are prompted to move the board between
   captures). One central placement gets the table plane right to a few mm but
   the camera pose wrong by several cm; four corners get it to ~3 mm / 0.2 deg.
       python scripts/calibrate_top_camera.py extrinsics --cam 1 \
           --origin 0.05 0.25 --origin 0.05 -0.10 --origin 0.25 0.25 --origin 0.25 -0.10
   Check renders/top_camera_check.png: the drawn grid should lie on the table.

Robot frame: origin at the base centre on the table, +x forward, +y left, +z up.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from server.color_perception import CAMERA_FILE, CameraCalib  # noqa: E402

SQUARES = (7, 5)        # columns, rows
SQUARE_MM = 30.0
MARKER_MM = 22.0
DICTIONARY = cv2.aruco.DICT_4X4_50
DPI = 300
MARGIN_MM = 10.0
W, H = 640, 480

# Board frame (OpenCV): origin at the top-left corner, x right, y down the page, z into the
# table. Laid as described above, robot = origin + BOARD_TO_ROBOT @ board.
BOARD_TO_ROBOT = np.diag([1.0, -1.0, -1.0])


def make_board(square_mm: float = SQUARE_MM) -> cv2.aruco.CharucoBoard:
    s = square_mm / 1000
    return cv2.aruco.CharucoBoard(SQUARES, s, s * MARKER_MM / SQUARE_MM,
                                  cv2.aruco.getPredefinedDictionary(DICTIONARY))


def board_image(board: cv2.aruco.CharucoBoard) -> np.ndarray:
    """Printable board at DPI with a white margin; pixel = MARGIN + board_mm * px_per_mm."""
    px_per_mm = DPI / 25.4
    size = (int(round(SQUARES[0] * SQUARE_MM * px_per_mm)), int(round(SQUARES[1] * SQUARE_MM * px_per_mm)))
    img = board.generateImage(size, marginSize=0)
    m = int(round(MARGIN_MM * px_per_mm))
    img = cv2.copyMakeBorder(img, m, m, m, m, cv2.BORDER_CONSTANT, value=255)
    # Orientation hints in the margin (outside the pattern, so detection is unaffected).
    cv2.putText(img, "TOP EDGE -> robot +x (forward).  Top-left corner = the --origin you measure.",
                (m, int(m * 0.7)), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 0, 3)
    cv2.circle(img, (m // 2, m // 2), m // 4, 0, -1)  # marks the top-left corner
    return img


def detect(image: np.ndarray, board: cv2.aruco.CharucoBoard):
    """Board corners in the image: (object points (N,3) in metres, image points (N,2)) or None."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    corners, ids, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(gray)
    if ids is None or len(ids) < 6:
        return None
    obj, img = board.matchImagePoints(corners, ids)
    return obj.reshape(-1, 3), img.reshape(-1, 2)


def extrinsics(views: list, board, K: np.ndarray, dist: np.ndarray) -> tuple:
    """Camera pose (R, t: p_cam = R p_robot + t) from images of the board lying on the table.

    views: [(image, (x, y) of the board's top-left corner in the robot frame), ...]
    All corners from all placements are expressed in the robot frame and solved together.
    """
    obj, img = [], []
    for k, (image, origin) in enumerate(views):
        found = detect(image, board)
        if found is None:
            raise RuntimeError(f"board not found in view {k + 1}")
        obj.append(np.array([origin[0], origin[1], 0.0]) + found[0] @ BOARD_TO_ROBOT.T)
        img.append(found[1])
    obj, img = np.vstack(obj), np.vstack(img)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise RuntimeError("solvePnP failed")
    R, _ = cv2.Rodrigues(rvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
    return R, tvec.ravel(), rms


def open_camera(index: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open camera {index}")
    return cap


def grab(cap: cv2.VideoCapture) -> np.ndarray:
    for _ in range(5):  # flush stale frames
        cap.read()
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("camera read failed")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def check_overlay(image: np.ndarray, calib: CameraCalib, path: Path) -> None:
    """Draw a 5 cm grid on the table plane and the robot base axes, to eyeball the result."""
    out = image.copy()
    line = lambda a, b, c, w: cv2.line(out, *[tuple(int(v) for v in q) for q in calib.project(np.array([a, b]))], c, w)
    for x in np.arange(0.0, 0.451, 0.05):
        line([x, -0.25, 0], [x, 0.25, 0], (255, 255, 0), 1)
    for y in np.arange(-0.25, 0.251, 0.05):
        line([0, y, 0], [0.45, y, 0], (255, 255, 0), 1)
    line([0, 0, 0], [0.1, 0, 0], (255, 0, 0), 3)  # +x red
    line([0, 0, 0], [0, 0.1, 0], (0, 255, 0), 3)  # +y green
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    print(f"check image -> {path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["board", "intrinsics", "extrinsics"])
    p.add_argument("--cam", type=int, default=1, help="OpenCV index of the top camera")
    p.add_argument("--square-mm", type=float, default=SQUARE_MM, help="measured square size on the print")
    p.add_argument("--frames", type=int, default=20, help="intrinsics: views to collect")
    p.add_argument("--origin", type=float, nargs=2, metavar=("X", "Y"), action="append",
                   help="extrinsics: board top-left corner in the robot frame, metres (repeat per placement)")
    args = p.parse_args()
    board = make_board(args.square_mm)

    if args.step == "board":
        path = ROOT / "renders" / "charuco_board.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), board_image(board))
        print(f"board -> {path}  (print at 100 %, {DPI} dpi; squares should measure {SQUARE_MM} mm)")
        return

    cap = open_camera(args.cam)
    if args.step == "intrinsics":
        obj_all, img_all = [], []
        print(f"move the board around in view; collecting {args.frames} views (Ctrl-C to stop early)")
        try:
            while len(obj_all) < args.frames:
                found = detect(grab(cap), board)
                if found is not None and len(found[0]) >= 12:
                    obj_all.append(found[0].astype(np.float32))
                    img_all.append(found[1].astype(np.float32))
                    print(f"  view {len(obj_all)}/{args.frames} ({len(found[0])} corners)")
                    time.sleep(0.7)  # time to move the board to a new pose
        except KeyboardInterrupt:
            pass
        if len(obj_all) < 8:
            raise SystemExit("need at least 8 views")
        rms, K, dist, _, _ = cv2.calibrateCamera(obj_all, img_all, (W, H), None, None)
        calib = (CameraCalib.load() if CAMERA_FILE.exists()
                 else CameraCalib(K.tolist(), [], np.eye(3).tolist(), [0, 0, 0], W, H))
        calib.K, calib.dist = K.tolist(), dist.ravel().tolist()
        calib.save()
        print(f"intrinsics saved to {CAMERA_FILE} (reprojection error {rms:.2f} px; < 1 px is good)")
        print("next: run the extrinsics step")
        return

    if not args.origin:
        p.error("extrinsics needs at least one --origin X Y (3-4 spread out is much better)")
    if not CAMERA_FILE.exists():
        p.error("run the intrinsics step first")
    calib = CameraCalib.load()
    views = []
    for k, origin in enumerate(args.origin):
        input(f"placement {k + 1}/{len(args.origin)}: board top-left corner at {origin}, then press Enter ")
        views.append((grab(cap), origin))
    R, t, rms = extrinsics(views, board, np.array(calib.K), np.array(calib.dist))
    image = views[-1][0]
    calib.R, calib.t = R.tolist(), t.tolist()
    calib.save()
    print(f"extrinsics saved to {CAMERA_FILE}: camera at {np.round(-R.T @ t, 3)} m "
          f"(reprojection error {rms:.2f} px)")
    check_overlay(image, calib, ROOT / "renders" / "top_camera_check.png")


if __name__ == "__main__":
    main()
