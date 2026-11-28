"""Open the interactive MuJoCo viewer on the scene (for humans, not the agent).

On macOS this must be run with `mjpython`, not `python`:
    mjpython scripts/view.py [--seed 0]

We use the passive viewer and step physics ourselves in real time. (The blocking
mujoco.viewer.launch() fails under mjpython on macOS.)
Use the camera menu in the left panel to switch to the `top` or `wrist` view.
"""

import argparse
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from server.scene import Scene  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    scene = Scene(args.seed)
    m, d = scene.model, scene.data

    with mujoco.viewer.launch_passive(m, d) as viewer:
        while viewer.is_running():
            start = time.perf_counter()
            mujoco.mj_step(m, d)
            viewer.sync()
            # Sleep off whatever is left of this timestep to run at real-time speed.
            remaining = m.opt.timestep - (time.perf_counter() - start)
            if remaining > 0:
                time.sleep(remaining)


if __name__ == "__main__":
    main()
