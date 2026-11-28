"""Run a fixed agent script on several seeds (regression test for the harness).

For each seed: reset, run the agent script in a fresh process (it only uses
harness.py), then evaluate with the privileged success check and save the
labelled episode. The robot server must already be running.

    python scripts/run_scripted.py agent_scripts/cube_to_box.py --seeds 11 1 2 3 4
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harness import observe, reset  # noqa: E402


def eval_call(endpoint: str, payload: dict | None = None) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:8765/eval/{endpoint}",
                                 data=json.dumps(payload or {}).encode(), method="POST")
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("script", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    args = parser.parse_args()

    results = []
    for seed in args.seeds:
        info = reset(seed)
        sim0, wall0 = observe()["sim_time"], time.perf_counter()
        proc = subprocess.run([sys.executable, str(args.script)], cwd=ROOT, capture_output=True,
                              text=True, env={**os.environ, "PYTHONPATH": str(ROOT)})
        wall = time.perf_counter() - wall0
        sim = observe()["sim_time"] - sim0
        success = eval_call("check_success")["success"]
        eval_call("end_episode")
        stop = next((l for l in proc.stdout.splitlines() if l.startswith("STOP")), None)
        results.append({"seed": seed, "task": info["task"], "success": success,
                        "sim_s": round(sim, 1), "wall_s": round(wall, 1),
                        "agent_stop": stop, "agent_error": proc.stderr.strip().splitlines()[-1:] or None})
        print(json.dumps(results[-1]), flush=True)

    n = sum(r["success"] for r in results)
    print(f"\n{n}/{len(results)} succeeded")


if __name__ == "__main__":
    main()
