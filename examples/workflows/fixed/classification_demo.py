"""Synthetic runnable classification example; no external model or company data.

The fake target records the declared model and produces a deterministic pairwise
response. Candidate source runs in a fresh Python subprocess, not in the loader.
This demonstrates binding/data flow; it is not a sandbox for untrusted code.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from alphahebe.integrations.bindings.source import SourceTree
from alphahebe.integrations.bindings.target_workspace import TargetWorkspace


def setup():
    scope = TargetWorkspace(
        subprocess.check_output(
            ["git", "-C", str(Path(__file__).parents[3]), "rev-parse", "HEAD"],
            text=True,
        ).strip(),
        ("prompt.py", "workflow.py", "tools.py"),
        ("main.py",),
        "main.py",
    )
    files = {
        "main.py": b"from workflow import run\n",
        "prompt.py": b"POLICY = 'same'\n",
        "tools.py": (
            b"def decide(difference, policy):\n"
            b"    if policy == 'compare':\n"
            b"        return 1 if difference > 0 else -1 if difference < 0 else 0\n"
            b"    return 0\n"
        ),
        "workflow.py": (
            b"from demo_model import compare\n"
            b"from prompt import POLICY\n"
            b"from tools import decide\n"
            b"def run(request):\n"
            b"    value = compare(request['left'], request['right'])\n"
            b"    return {'final_score': decide(value, POLICY)}\n"
        ),
    }
    return scope, scope.snapshot(SourceTree(scope.revision, files)), None


def make_executor(scope, target_model):
    if not isinstance(target_model, dict):
        raise ValueError("Synthetic execution requires a target model declaration")
    if target_model["provider"] != "synthetic":
        raise ValueError("The demo only implements provider synthetic")
    if target_model["model"] not in {"deterministic-pairwise", "always-same"}:
        raise ValueError("The demo implements deterministic-pairwise and always-same")
    if target_model.get("backend") != "synthetic":
        raise ValueError("The demo backend must be synthetic")
    if target_model.get("options"):
        raise ValueError("The demo has no target options")
    if set(target_model) - {"provider", "model", "backend", "options"}:
        raise ValueError("The demo has no transport or credential settings")
    model = copy.deepcopy(target_model)

    def execute(candidate, public_input, *, execution_id, timeout_s):
        candidate = scope.snapshot(candidate)
        program = (
            "import json,sys,types\n"
            "sys.path.insert(0, '.')\n"
            "request = json.loads(sys.stdin.read())\n"
            "calls = []\n"
            "def compare(left,right):\n"
            "    pairwise = request['model']['model']=='deterministic-pairwise'\n"
            "    result = left-right if pairwise else 0\n"
            "    calls.append({'service':'model','status':'complete',"
            "'messages':[{'role':'user','content':json.dumps({'left':left,'right':right})}],"
            "'result':{'difference':result},'model_identity':request['model']})\n"
            "    return result\n"
            "service = types.ModuleType('demo_model')\n"
            "service.compare = compare\n"
            "sys.modules['demo_model'] = service\n"
            "from main import run\n"
            "result = run(request['public_input'])\n"
            "print(json.dumps({'calls':calls,'result':result}))\n"
        )
        with tempfile.TemporaryDirectory(prefix="hebe-classification-demo-") as directory:
            root = Path(directory)
            for path, content in candidate.files.items():
                destination = root / path
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(content)
            response = subprocess.run(
                [sys.executable, "-I", "-S", "-c", program],
                input=json.dumps({"public_input": public_input, "model": model}),
                text=True,
                capture_output=True,
                check=True,
                timeout=timeout_s,
                cwd=root,
                env={"PATH": "/usr/bin:/bin"},
            )
        evidence = json.loads(response.stdout)
        score = evidence["result"]["final_score"]
        if type(score) is not int or score not in {-2, -1, 0, 1, 2} or not evidence["calls"]:
            raise ValueError("Demo returned no model call or invalid final_score")
        prediction = "left" if score > 0 else "right" if score < 0 else "same"
        return {"prediction": prediction, "evidence": evidence}

    execute.identity = model
    return execute
