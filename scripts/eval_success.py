"""EVALUATION ONLY: ask the server whether the cube is in the box (privileged sim state).

Agents must never run this. It exists for humans and benchmark scripts.
    python scripts/eval_success.py
"""

import json
import urllib.request

req = urllib.request.Request("http://127.0.0.1:8765/eval/check_success", data=b"{}", method="POST")
with urllib.request.urlopen(req) as resp:
    print(json.dumps(json.loads(resp.read()), indent=2))
