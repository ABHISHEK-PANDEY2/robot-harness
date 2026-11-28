"""Check the real SO-101 against the model, by hand, with torque OFF. Nothing moves.

Prints every joint as LeRobot reads it and as the model sees it (after
config/real_joint_map.json), plus the TCP pose from forward kinematics.
Move the arm by hand: with --viewer the sim twin should copy every motion.
If a joint turns the wrong way, flip its sign; if it is offset, fix its offset.

    python scripts/real_check.py --serial-port /dev/tty.usbmodemXXXX
    mjpython scripts/real_check.py --serial-port /dev/tty.usbmodemXXXX --viewer

Offsets in one step: run with --set-zero, then within the countdown hold the arm
in the model's zero pose (renders/model_zero_pose.png, written by --render-zero):
upper arm vertical, forearm and gripper pointing straight forward, gripper jaws
opening up/down with the fixed jaw underneath. One second of readings is
averaged. Signs are not changed automatically: check them in the viewer.
"""

import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from server.ik import IK  # noqa: E402
from server.robot import JOINT_MAP_FILE, RealRobot  # noqa: E402
from server.scene import ARM_JOINTS, GRIPPER_JOINT, ROBOT_XML  # noqa: E402


def render_zero_pose(path: Path) -> None:
    """Picture of the model at all-zero joint angles, to pose the real arm the same way."""
    from PIL import Image

    model = mujoco.MjModel.from_xml_path(str(ROBOT_XML))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.1, 0.0, 0.15]
    cam.distance, cam.azimuth, cam.elevation = 0.7, 90, -10  # from the robot's left side
    with mujoco.Renderer(model, 480, 640) as r:
        r.update_scene(data, cam)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(r.render()).save(path)
    print(f"model zero pose (side view) -> {path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--serial-port")
    p.add_argument("--robot-id", default="my_follower")
    p.add_argument("--viewer", action="store_true", help="mirror the arm in a MuJoCo viewer (mjpython)")
    p.add_argument("--set-zero", action="store_true", help="save offsets: the arm is held in the zero pose")
    p.add_argument("--countdown", type=int, default=10, help="--set-zero: seconds to get into the pose")
    p.add_argument("--render-zero", action="store_true", help="only render the model zero pose and exit")
    args = p.parse_args()

    if args.render_zero:
        return render_zero_pose(ROOT / "renders" / "model_zero_pose.png")
    if not args.serial_port:
        p.error("--serial-port is required (find it with `lerobot-find-port`)")

    hw = RealRobot(args.serial_port, robot_id=args.robot_id, allow_motion=False, cameras={})  # torque off
    if args.set_zero:
        for s in range(args.countdown, 0, -1):
            print(f"hold the zero pose... {s}", flush=True)
            time.sleep(1)
        samples = []
        hw.advance(1.0, lambda t: samples.append(hw._measured_lerobot()))
        raw = {j: float(np.mean([s[j] for s in samples])) for j in ARM_JOINTS}
        hw.map.offset_deg = {j: round(-hw.map.sign[j] * raw[j], 2) for j in ARM_JOINTS}
        hw.map.save()
        print(f"read {len(samples)} samples; offsets saved to {JOINT_MAP_FILE}:")
        for j in ARM_JOINTS:
            print(f"  {j:14s} {hw.map.offset_deg[j]:7.1f} deg")
        hw.close()
        return

    ik = IK(hw.model)
    viewer = None
    if args.viewer:
        import mujoco.viewer
        data = mujoco.MjData(hw.model)
        viewer = mujoco.viewer.launch_passive(hw.model, data)
        qadr = [hw.model.joint(j).qposadr[0] for j in ARM_JOINTS + [GRIPPER_JOINT]]

    print(f"joint map: {'VERIFIED' if hw.map.verified else 'NOT verified'} ({JOINT_MAP_FILE})")
    print("move the arm by hand; Ctrl-C to stop (torque stays off)\n")
    try:
        while viewer is None or viewer.is_running():
            hw.advance(0.2, lambda t: None)  # read-only: allow_motion=False sends nothing
            raw, q = hw._measured_lerobot(), hw.q_arm()
            pos, pitch, _ = ik.forward(q)
            cols = "  ".join(f"{j[:8]:>8} {raw[j]:7.1f}->{np.rad2deg(v):7.1f}" for j, v in zip(ARM_JOINTS, q))
            print(f"\r{cols}  grip {raw[GRIPPER_JOINT]:5.1f}  tcp {np.round(pos, 3)} "
                  f"pitch {np.rad2deg(pitch):5.1f}", end="", flush=True)
            if viewer is not None:
                data.qpos[qadr] = [*q, hw.gripper_angle()]
                mujoco.mj_forward(hw.model, data)
                viewer.sync()
    except KeyboardInterrupt:
        pass
    finally:
        print()
        hw.close()


if __name__ == "__main__":
    main()
