"""Source candidate/controller wiring with explicitly constructed execution outcomes."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("alphadiana.benchmarks.base")

from alphahebe._internal.json_file import digest
from alphahebe.optimization.evidence import ExecutionEvidence
from alphahebe.optimization.lifecycle.contracts.session import OptimizerSessionResult
from alphahebe.runs import RunRepository
from alphahebe.workflows.fixed.runtime import run_pipeline
from alphahebe.workflows.fixed.tasks import pi_native_program as module
from tests.integration.pi.test_session import real_pi as real_pi
from tests.integration.workflows.fixed.test_pi_native_program import (
    PRIVATE_SENTINEL,
    recipe,
    save_recipe,
)
from tests.integration.workflows.fixed.test_pi_native_program import (
    catalog as catalog,
)
from tests.integration.workflows.fixed.test_pi_native_program import (
    native_sdk_provider as native_sdk_provider,
)

FILES = {
    "harness.mjs": "export default async function(){ return 'baseline'; }\n",
    "tools.mjs": "export const check = () => 'baseline';\n",
}


def _assistant(text="Done.", *, reason="stop"):
    return {"role": "assistant", "stopReason": reason, "content": [{"type": "text", "text": text}]}


def _submission_turn(source, call_id, *, is_error=False):
    return [
        {"role": "user", "content": "Constructed public task or review"},
        {
            "role": "assistant",
            "stopReason": "toolUse",
            "content": [
                {
                    "type": "toolCall",
                    "id": call_id,
                    "name": "submit_answer",
                    "arguments": {"text": source},
                }
            ],
        },
        {
            "role": "toolResult",
            "toolCallId": call_id,
            "toolName": "submit_answer",
            "isError": is_error,
        },
        _assistant(),
    ]


@pytest.mark.parametrize(
    ("messages", "draft", "expected"),
    [
        (
            _submission_turn("print('tool draft')\n", "fixture"),
            {"source": "print('tool draft')\n", "toolCallId": "fixture"},
            "print('tool draft')\n",
        ),
        (
            [{"role": "user", "content": "task"}, _assistant("print('final text')\n")],
            None,
            "print('final text')\n",
        ),
        ([{"role": "user", "content": "No model reply"}], None, None),
        *[
            (
                [{"role": "user", "content": "task"}, _assistant("partial", reason=reason)],
                {"source": "print('old draft')\n", "toolCallId": "fixture"},
                None,
            )
            for reason in ("error", "aborted", "length", "toolUse")
        ],
        ([{"role": "user", "content": "task"}, _assistant("")], None, None),
        (
            _submission_turn("print('A')\n", "old")
            + [{"role": "user", "content": "Review it"}, _assistant("print('B')\n")],
            {"source": "print('A')\n", "toolCallId": "old"},
            "print('B')\n",
        ),
        (
            _submission_turn("print('A')\n", "old") + _submission_turn("print('C')\n", "new"),
            {"source": "print('C')\n", "toolCallId": "new"},
            "print('C')\n",
        ),
        (
            _submission_turn("print('A')\n", "old") + [{"role": "user", "content": "Review it"}],
            {"source": "print('A')\n", "toolCallId": "old"},
            None,
        ),
        (
            _submission_turn("print('A')\n", "fixture", is_error=True)[:-1]
            + [_assistant("print('B')\n")],
            {"source": "print('A')\n", "toolCallId": "fixture"},
            "print('B')\n",
        ),
        (
            _submission_turn("print('A')\n", "fixture")[:-1] + [_assistant("print('B')\n")],
            {"source": "print('not the recorded argument')\n", "toolCallId": "fixture"},
            "print('B')\n",
        ),
    ],
    ids=[
        "tool-draft-stop",
        "text-stop",
        "no-assistant",
        "error",
        "aborted",
        "length",
        "tool-use",
        "empty-stop",
        "review-final-text-replaces-old-draft",
        "review-new-tool-draft",
        "review-no-assistant",
        "errored-tool-result-not-used",
        "tool-argument-mismatch-not-used",
    ],
)
def test_seed_source_example_collects_only_successful_terminal_output(messages, draft, expected):
    """Execute the real example modules; only the Pi session/model output is constructed."""
    node = shutil.which(os.environ.get("ALPHAHEBE_TEST_NODE") or "node")
    if node is None:
        pytest.skip("Node is required to execute the JavaScript source example")
    entrypoint = (
        Path(__file__).resolve().parents[4]
        / "tests/fixtures/legacy_examples/integrations/pi_harness/main.mjs"
    )
    script = """
import {pathToFileURL} from 'node:url';
const {default: run} = await import(pathToFileURL(process.argv[1]));
const fixture = JSON.parse(process.argv[2]);
const submitted = [];
let disposed = 0;
let calls = 0;
let error = null;
try {
  await run({input: {problem: 'Constructed public task'},
    createSession: async ({tools}) => ({
      messages: fixture.messages,
      prompt: async () => {
        calls++;
        if (fixture.draft !== null) {
          await tools[0].execute(fixture.draft.toolCallId, {text: fixture.draft.source});
        }
      },
      dispose: async () => { disposed++; },
    }),
    submit: async (answer) => { submitted.push(answer); },
  });
} catch (failure) { error = failure.message; }
process.stdout.write(JSON.stringify({submitted, disposed, calls, error}));
"""
    result = subprocess.run(
        [
            node,
            "--input-type=module",
            "-e",
            script,
            str(entrypoint),
            json.dumps({"messages": messages, "draft": draft}),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    observed = json.loads(result.stdout)
    assert observed["disposed"] == 1 and observed["calls"] == 1
    if expected is None:
        assert observed["submitted"] == [] and observed["error"]
    else:
        assert observed["submitted"] == [expected] and observed["error"] is None


@pytest.fixture
def source_workspace(tmp_path):
    workspace = tmp_path / "pi-source"
    workspace.mkdir()
    for path, text in FILES.items():
        (workspace / path).write_text(text)

    def git(*args):
        return subprocess.check_output(["git", "-C", str(workspace), *args], text=True).strip()

    git("init", "-q")
    git("add", ".")
    git(
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-qm",
        "fixture",
    )
    return workspace, git("rev-parse", "HEAD")


def source_recipe(tmp_path, catalog, source_workspace, **kwargs):
    data = recipe(tmp_path, catalog, **kwargs)
    workspace, revision = source_workspace
    data["candidate"] = {
        "kind": "source",
        "options": {
            "workspace": str(workspace),
            "revision": revision,
            "mutable_files": list(FILES),
        },
    }
    data["models"]["target"]["options"]["require_tool_call"] = False
    data["execution"]["options"]["harness"] = {"entrypoint": "harness.mjs", "timeout_seconds": 1}
    return data


class SourceSession:
    identity = {"backend": "CONSTRUCTED-source-optimizer"}

    def __init__(self):
        self.calls = 0
        self.seen = []

    def proposed_files(self):
        return {path: text + "// improved\n" for path, text in FILES.items()}

    def run(self, prompt, *, system_prompt, skills, tools, on_event):
        self.calls += 1
        self.seen.append(prompt + system_prompt)
        tools = {tool.name: tool.handler for tool in tools}
        self.seen.append(json.dumps(tools["read_context"]({})))
        tools["evaluate_candidate"]({"candidate_id": "baseline"})
        step = tools["begin_parent_iteration"]({"parent_id": "baseline"})
        diagnosis = tools["record_diagnosis"](
            {
                "candidate_id": "baseline",
                "evidence_ids": step["evidence"]["evidence_ids"],
                "finding": "CONSTRUCTED public score can improve",
                "hypothesis": "Change actual modules",
                "proposed_change": "Modify both allowlisted source files",
                "validation_plan": "Execute source bytes and compare independent measurements",
            }
        )["diagnosis_id"]
        candidate = tools["propose_candidate"](
            {
                "parent_id": "baseline",
                "files": self.proposed_files(),
                "diagnosis_id": diagnosis,
                "rationale": "CONSTRUCTED source proposal",
            }
        )["candidate_id"]
        tools["evaluate_candidate"]({"candidate_id": candidate})
        tools["begin_parent_iteration"]({"parent_id": candidate})
        return OptimizerSessionResult("CONSTRUCTED done", {}, (), self.identity)


@pytest.fixture
def source_backend(monkeypatch):
    dispatched, preflights = [], []
    monkeypatch.setattr(
        module,
        "NativePythonRunner",
        lambda config: SimpleNamespace(
            preflight=lambda: {"schema": "CONSTRUCTED-no-solver"}, close=lambda: None
        ),
    )

    class Runtime:
        def __init__(self, target, config):
            self.target, self.config = target, config

        @property
        def identity(self):
            return {"runtime": "CONSTRUCTED-source", "limits": asdict(self.config)}

        def preflight(self):
            preflights.append(self.target.model)
            return self.identity

        def validate_files(self, files):
            if self.config.entrypoint not in files or any(
                b"syntax-bad" in value for value in files.values()
            ):
                raise ValueError("CONSTRUCTED invalid source")

    class Executor:
        def __init__(self, root, envelope, *, materializer, target, harness, execution_context):
            self.root, self.envelope, self.materializer = root, envelope, materializer
            self.target, self.harness = target, harness
            self.identity = {
                "runtime": "CONSTRUCTED-native-source",
                "envelope": envelope.public_identity(),
                "target": target.model,
            }

        def execute(self, payload, *, candidate_id, timeout_s=None):
            tree = self.materializer.load(payload)
            authority = self.envelope.configuration["benchmark_config"]["authority"]
            score = 0.8 if all(b"// improved" in value for value in tree.files.values()) else 0.4
            if (
                authority == "promotion"
                and self.envelope.configuration["benchmark_config"]["task"]["id"] == "beta"
                and score == 0.8
            ):
                score = 0.1
            if authority == "final_held_out":
                score = 0.1
            dispatched.append(
                {
                    "files": dict(tree.files),
                    "authority": authority,
                    "digest": hashlib.sha256(payload.content).hexdigest(),
                }
            )
            return ExecutionEvidence(
                candidate_id,
                "complete",
                artifact_digest=hashlib.sha256(payload.content).hexdigest(),
                evaluator_digest=digest(self.identity),
                score=score,
                rewards=(score,),
            )

    monkeypatch.setattr(module, "PiSourceTargetRunner", Runtime)
    monkeypatch.setattr(module, "PiSourceTargetDianaExecutor", Executor)
    monkeypatch.setattr(
        module,
        "pi_source_training_projection",
        lambda **kwargs: (
            lambda evidence: {
                "execution": {"fixture": "CONSTRUCTED source feedback", "score": evidence.score}
            }
        ),
    )
    return dispatched, preflights


def test_source_yaml_mutates_actual_modules_exports_and_resumes(
    tmp_path, catalog, source_workspace, source_backend
):
    dispatched, preflights = source_backend
    data = source_recipe(tmp_path, catalog, source_workspace)
    session = SourceSession()
    result = run_pipeline(save_recipe(tmp_path, data), session=session)
    assert result["candidate_kind"] == "source" and result["acceptance"]["promoted"]
    context = "\n".join(session.seen)
    assert "source_api.txt" in context and "createSession" in context
    assert "max_model_calls" in context and "no TypeScript" in context
    selected = json.loads((tmp_path / "run/selected.json").read_text())
    assert set(selected) == set(FILES) and all("// improved" in text for text in selected.values())
    assert any(
        all(b"// improved" in value for value in row["files"].values()) for row in dispatched
    )
    repository = RunRepository(tmp_path / "run/history")
    payload = repository.load_payload(result["selected_version"])
    assert hashlib.sha256(payload.content).hexdigest() == result["artifact_digest"]
    spent = len(dispatched)
    data["run"]["resume"] = True
    assert run_pipeline(save_recipe(tmp_path, data), session=session) == result
    assert len(dispatched) == spent and session.calls == 1 and len(preflights) == 1
    assert {path: (source_workspace[0] / path).read_text() for path in FILES} == FILES


def test_source_final_audit_stays_protected(tmp_path, catalog, source_workspace, source_backend):
    dispatched, _ = source_backend
    data = source_recipe(tmp_path, catalog, source_workspace, benchmark="arc_agi_2")
    session = SourceSession()
    result = run_pipeline(save_recipe(tmp_path, data), session=session)
    assert result["acceptance"]["final_audit"]["score"] == 0.1
    assert sum(row["authority"] == "final_held_out" for row in dispatched) == 1
    assert PRIVATE_SENTINEL not in "\n".join(session.seen)


def test_source_protected_rejection_exports_exact_baseline_and_resumes(
    tmp_path, catalog, source_workspace, source_backend
):
    dispatched, _ = source_backend
    data = source_recipe(tmp_path, catalog, source_workspace, benchmark="beta")
    session = SourceSession()
    result = run_pipeline(save_recipe(tmp_path, data), session=session)
    assert not result["acceptance"]["promoted"] and result["selected"] == "baseline"
    assert result["acceptance"]["before"] == 0.4 and result["acceptance"]["after"] == 0.1
    selected_path = tmp_path / "run/selected.json"
    assert json.loads(selected_path.read_text()) == FILES
    repository = RunRepository(tmp_path / "run/history")
    assert repository.current_version(data["run"]["id"]) == result["selected_version"]
    expected = repository.load_payload(result["selected_version"]).content
    assert (tmp_path / "run/selected/payload.bin").read_bytes() == expected
    before = selected_path.read_bytes()
    count = len(dispatched)
    data["run"]["resume"] = True
    assert run_pipeline(save_recipe(tmp_path, data), session=session) == result
    assert selected_path.read_bytes() == before and len(dispatched) == count and session.calls == 1


@pytest.mark.parametrize("change", ["agent", "mutable_paths", "harness", "tool-flag", "syntax"])
def test_source_configuration_conflicts_fail_before_optimizer(
    tmp_path, catalog, source_workspace, source_backend, change
):
    dispatched, _ = source_backend
    data = source_recipe(tmp_path, catalog, source_workspace)
    if change in {"agent", "mutable_paths"}:
        data["candidate"]["options"][change] = {} if change == "agent" else []
    elif change == "harness":
        del data["execution"]["options"]["harness"]
    elif change == "tool-flag":
        data["models"]["target"]["options"]["require_tool_call"] = True
    else:
        workspace, _ = source_workspace
        (workspace / "harness.mjs").write_text("syntax-bad\n")
        subprocess.check_call(["git", "-C", str(workspace), "add", "."])
        subprocess.check_call(
            [
                "git",
                "-C",
                str(workspace),
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.invalid",
                "commit",
                "-qm",
                "invalid fixture",
            ]
        )
        data["candidate"]["options"]["revision"] = subprocess.check_output(
            ["git", "-C", str(workspace), "rev-parse", "HEAD"], text=True
        ).strip()
    session = SourceSession()
    with pytest.raises(ValueError):
        run_pipeline(save_recipe(tmp_path, data), session=session)
    assert session.calls == 0 and not dispatched


def test_source_changes_refuse_resume_without_new_calls(
    tmp_path, catalog, source_workspace, source_backend
):
    dispatched, _ = source_backend
    data = source_recipe(tmp_path, catalog, source_workspace)
    session = SourceSession()
    run_pipeline(save_recipe(tmp_path, data), session=session)
    count = len(dispatched)
    data["run"]["resume"] = True
    data["execution"]["options"]["harness"]["max_model_calls"] = 2
    with pytest.raises(ValueError, match="configuration changed"):
        run_pipeline(save_recipe(tmp_path, data), session=session)
    assert len(dispatched) == count and session.calls == 1


@pytest.mark.skipif(
    os.environ.get("ALPHAHEBE_NATIVE_RECIPE_INTEGRATION") != "1"
    or sys.platform not in {"darwin", "linux"},
    reason="Opt in to installed-package Pi source/Diana/native integration",
)
@pytest.mark.parametrize("layout", ["standard", "relocated-unicode-home"])
def test_real_pi_source_modules_diana_scoring_export_and_sealed_resume(
    tmp_path, catalog, real_pi, native_sdk_provider, monkeypatch, layout
):
    """Only optimizer decisions/provider responses are constructed; targets truly execute."""
    import alphahebe

    if "site-packages" not in Path(alphahebe.__file__).parts:
        pytest.skip("A fresh noneditable install is required for identity-bound Diana workers")
    node, sdk = real_pi
    if layout == "relocated-unicode-home":
        location = tmp_path / "another account 空间 café"
        home = location / "user home 用户"
        scratch = location / "temporary files 临时"
        home.mkdir(parents=True)
        scratch.mkdir()
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setenv("TMPDIR", str(scratch))
        external_sdk = home / "runtime/node_modules/@earendil-works/pi-coding-agent"
        external_sdk.parent.mkdir(parents=True)
        external_sdk.symlink_to(sdk, target_is_directory=True)
        external_node = home / "runtime/bin/node"
        external_node.parent.mkdir(parents=True)
        external_node.symlink_to(node)
        node, sdk = str(external_node), external_sdk
        tmp_path = location / "experiments 实验"
        tmp_path.mkdir()
        monkeypatch.chdir(location)
    endpoint, requests = native_sdk_provider
    monkeypatch.setenv("NATIVE_RECIPE_TEST_KEY", "constructed-local-provider-key")
    seed = (
        Path(__file__).resolve().parents[4]
        / "tests/fixtures/legacy_examples/integrations/pi_harness"
    )
    baseline = {path.name: path.read_text() for path in sorted(seed.glob("*.mjs"))}
    assert len(baseline) == 5
    workspace = tmp_path / "real-pi-source"
    workspace.mkdir()
    for name, content in baseline.items():
        (workspace / name).write_text(content)
    subprocess.check_call(["git", "-C", str(workspace), "init", "-q"])
    subprocess.check_call(["git", "-C", str(workspace), "add", "."])
    subprocess.check_call(
        [
            "git",
            "-C",
            str(workspace),
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-qm",
            "real runtime fixture",
        ]
    )
    revision = subprocess.check_output(
        ["git", "-C", str(workspace), "rev-parse", "HEAD"], text=True
    ).strip()
    data = source_recipe(tmp_path, catalog, (workspace, revision))
    data["task"]["options"]["catalog"] = os.path.relpath(catalog, tmp_path)
    data["candidate"]["options"]["workspace"] = os.path.relpath(workspace, tmp_path)
    data["candidate"]["options"]["mutable_files"] = list(baseline)
    data["models"]["target"].update(
        provider="native-target-fixture", base_url=endpoint, api_key_env="NATIVE_RECIPE_TEST_KEY"
    )
    data["models"]["target"]["options"].update(
        node=node,
        sdk_path=str(sdk),
        timeout_seconds=40,
        request_timeout_seconds=10,
    )
    if layout == "relocated-unicode-home":
        data["models"]["target"]["options"]["node"] = os.path.relpath(node, tmp_path)
        data["models"]["target"]["options"]["sdk_path"] = os.path.relpath(sdk, tmp_path)
    data["execution"]["options"]["harness"] = {
        "entrypoint": "main.mjs",
        "timeout_seconds": 40,
        "max_model_calls": 6,
        "max_tool_calls": 4,
    }
    data["execution"]["options"]["native"]["timeout_seconds"] = 10
    data["execution"]["timeout_seconds"] = 400

    class ModularSession(SourceSession):
        def proposed_files(self):
            changed = dict(baseline)
            changed["prompts.mjs"] = changed["prompts.mjs"].replace(
                "Solve the public task", "Improve public checks. Solve the public task"
            )
            changed["workflow.mjs"] = changed["workflow.mjs"].replace(
                "await session.prompt(publicTask);",
                "await session.prompt(publicTask);\n"
                '  await session.prompt("Check the current draft.");',
            )
            assert changed["workflow.mjs"] != baseline["workflow.mjs"]
            return changed

    session = ModularSession()
    result = run_pipeline(save_recipe(tmp_path, data), session=session)
    assert result["acceptance"]["promoted"]
    assert (result["acceptance"]["before"], result["acceptance"]["after"]) == (0.4, 0.8)
    assert {request["model"] for request in requests} == {"target-a"}
    assert PRIVATE_SENTINEL not in json.dumps(requests)
    repository = RunRepository(tmp_path / "run/history")
    selected = repository.load_payload(result["selected_version"])
    assert (tmp_path / "run/selected/payload.bin").read_bytes() == selected.content
    exported = json.loads((tmp_path / "run/selected.json").read_text())
    assert exported == session.proposed_files()
    call_counts = set()
    for path in (tmp_path / "run/private/executions").rglob("result.json"):
        for row in json.loads(path.read_text())["records"]:
            trace = row["metadata"]["target_source_trace"]
            assert set(trace["source_files"]) == set(baseline)
            assert trace["answer_sha256"] == row["score_metadata"]["source_sha256"]
            assert trace["generated_source"].startswith("def solve_alpha():")
            submissions = [
                block
                for request in trace["broker_trace"]["requests"]
                for block in request["response"]["content"]
                if block["type"] == "toolCall" and block["name"] == "submit_answer"
            ]
            assert len(submissions) == (1 if trace["usage"]["model_calls"] == 2 else 2)
            assert len({submission["id"] for submission in submissions}) == len(submissions)
            assert trace["generated_source"] == submissions[-1]["arguments"]["text"]
            if len(submissions) == 2:
                assert submissions[0]["arguments"]["text"].endswith("user turn 1\n")
                assert trace["generated_source"].endswith("user turn 2\n")
                assert trace["generated_source"] != submissions[0]["arguments"]["text"]
            call_counts.add(trace["usage"]["model_calls"])
    assert call_counts == {2, 4}
    count = len(requests)
    records = repository.list_executions(data["run"]["id"])
    assert records and all(record.status == "complete" for record in records)
    original = (tmp_path / "run/result.json").read_bytes()
    data["run"]["resume"] = True
    monkeypatch.delenv("NATIVE_RECIPE_TEST_KEY")
    assert run_pipeline(save_recipe(tmp_path, data), session=session) == result
    assert len(requests) == count and session.calls == 1
    assert (tmp_path / "run/result.json").read_bytes() == original
    assert {name: (workspace / name).read_text() for name in baseline} == baseline
