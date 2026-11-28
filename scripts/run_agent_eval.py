"""Evaluate a frontier LLM agent: one fresh Claude Code session per seed.

For each seed:
  1. reset the episode (privileged runner side)
  2. start a NEW headless `claude -p` session in an isolated work directory that
     contains only harness.py and AGENT.md, so the agent cannot read server code,
     simulator state or the success check
  3. when the session ends, evaluate with the privileged success check, label
     and save the episode, and pull metrics from the episode's log.jsonl

The robot server must already be running (python -m server.app).

    python scripts/run_agent_eval.py --seeds $(seq 100 119) --out results/agent_eval.jsonl
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harness import SERVER, reset  # noqa: E402

AGENT_CALLS = {"observe", "objects", "move"}

PROMPT = """You are controlling a robot arm through harness.py in this directory.
Read AGENT.md first and follow its rules exactly. The episode is already reset;
do NOT call reset().

Task: {task}

Write and run short Python scripts (python3 script.py) that use only harness.py.
Look at the camera images (Read the PNG paths returned) after every move to check
what actually happened. Never import mujoco or read files outside this directory
and the image paths the harness returns. Stop when you believe the task is done,
or when it can't be done; then reply with one line: DONE or GAVE_UP and why."""


def eval_call(endpoint: str, payload: dict | None = None) -> dict:
    req = urllib.request.Request(f"{SERVER}/eval/{endpoint}",
                                 data=json.dumps(payload or {}).encode(), method="POST")
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read())


def episode_metrics(run_dir: Path) -> dict:
    """Agent calls, refusals, events and sim time, from the episode's call log."""
    rows = [json.loads(line) for line in open(run_dir / "log.jsonl")]
    calls = [r for r in rows if r["call"] in AGENT_CALLS]
    sim_times = [r["result"]["sim_time"] for r in rows
                 if isinstance(r.get("result"), dict) and "sim_time" in r["result"]]
    events = [e for r in calls if r["call"] == "move" and r["ok"] for e in r["result"].get("events", [])]
    return {"agent_calls": len(calls),
            "moves": sum(r["call"] == "move" for r in calls),
            "refusals": sum(not r["ok"] for r in calls),
            "events": events,
            "sim_s": round(max(sim_times) - min(sim_times), 1) if sim_times else 0.0}


def run_session(task: str, workdir: Path, runs_dir: Path, model: str, timeout_s: float) -> dict:
    cmd = ["claude", "-p", PROMPT.format(task=task),
           "--model", model,
           "--output-format", "json",
           "--no-session-persistence",
           "--setting-sources", "local",          # no user hooks/plugins: a clean agent
           "--strict-mcp-config",                 # no MCP servers
           "--allowedTools", "Bash", "Read", "Write", "Edit",
           "--add-dir", str(runs_dir)]            # so it can open the camera images
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, timeout=timeout_s)
        out = json.loads(proc.stdout) if proc.stdout.strip().startswith("{") else {}
        return {"wall_s": round(time.perf_counter() - t0, 1), "timed_out": False,
                "final": (out.get("result") or proc.stderr[-300:]).strip()[-300:],
                "turns": out.get("num_turns"), "cost_usd": out.get("total_cost_usd")}
    except subprocess.TimeoutExpired:
        return {"wall_s": round(time.perf_counter() - t0, 1), "timed_out": True,
                "final": "TIMEOUT", "turns": None, "cost_usd": None}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--model", default="claude-opus-5-5")
    parser.add_argument("--timeout", type=float, default=1500, help="seconds per session")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "agent_eval.jsonl")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    for seed in args.seeds:
        info = reset(seed)
        run_dir = Path(info["run_dir"])
        workdir = ROOT / "agent_sessions" / f"{run_dir.name}_seed{seed}"
        workdir.mkdir(parents=True, exist_ok=True)
        for name in ("harness.py", "AGENT.md"):
            shutil.copy(ROOT / name, workdir / name)

        session = run_session(info["task"], workdir, ROOT / "runs", args.model, args.timeout)
        success = eval_call("check_success")["success"]
        eval_call("end_episode", {"failure_cause": None if success else
                                  ("timeout" if session["timed_out"] else "agent")})
        row = {"seed": seed, "task": info["task"], "success": success, "run_dir": str(run_dir),
               **episode_metrics(run_dir), **session}
        with open(args.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
