"""Real Seatbelt/SDK with a constructed localhost provider, never a live account."""

import copy
import hashlib
import json
import os
import sys
import tempfile
import threading
from dataclasses import asdict, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

psutil = pytest.importorskip("psutil")

from alphahebe._internal.json_file import digest  # noqa: E402
from alphahebe.integrations.pi import PiOptimizerConfig  # noqa: E402
from alphahebe.integrations.pi.source_target import (  # noqa: E402
    PiSourceTargetCleanupError,
    PiSourceTargetConfig,
    PiSourceTargetError,
    PiSourceTargetRunner,
)
from tests.integrations.pi.test_session import real_pi as real_pi  # noqa: E402

pytestmark = pytest.mark.skipif(
    sys.platform not in {"darwin", "linux"}
    or (sys.platform == "linux" and os.environ.get("ALPHAHEBE_LINUX_INTEGRATION") != "1"),
    reason="Requires macOS Seatbelt or explicit Linux bubblewrap integration opt-in",
)


@pytest.fixture
def provider():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            if "force-provider-error" in json.dumps(request["messages"]):
                self.send_response(403)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    json.dumps(
                        {
                            "error": {
                                "message": "Constructed denied: constructed-not-a-real-secret",
                                "type": "authentication_error",
                            }
                        }
                    ).encode()
                )
                return
            tools = request.get("tools", [])
            already_called = any(row.get("role") == "tool" for row in request["messages"])
            if tools and not already_called:
                delta = {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "source-submit",
                            "type": "function",
                            "function": {
                                "name": "submit_answer",
                                "arguments": json.dumps({"text": "def solve():\n    return 0.8\n"}),
                            },
                        }
                    ]
                }
                if "two-tools" in json.dumps(request["messages"]):
                    second = copy.deepcopy(delta["tool_calls"][0])
                    second["index"], second["id"] = 1, "source-submit-2"
                    delta["tool_calls"].append(second)
                finish = "tool_calls"
            else:
                delta, finish = {"content": "def solve():\n    return 0.8\n"}, "stop"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            row = {
                "id": "source-fixture",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": request["model"],
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
            self.wfile.write(("data: " + json.dumps(row) + "\n\n").encode())
            row["choices"] = [{"index": 0, "delta": {}, "finish_reason": finish}]
            row["usage"] = {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20}
            self.wfile.write(("data: " + json.dumps(row) + "\n\ndata: [DONE]\n\n").encode())
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.fixture
def runner(real_pi, provider, monkeypatch):
    node, sdk = real_pi
    endpoint, _ = provider
    monkeypatch.setenv("PI_SOURCE_TEST_KEY", "constructed-not-a-real-secret")
    target = PiOptimizerConfig(
        provider="source-fixture",
        model="source-test-model",
        node=node,
        sdk_path=sdk,
        base_url=endpoint,
        api_key_env="PI_SOURCE_TEST_KEY",
        isolate_process_group=False,
        thinking_level="medium",
        timeout_seconds=30,
        request_timeout_seconds=5,
    )
    return PiSourceTargetRunner(target, PiSourceTargetConfig(timeout_seconds=30))


SOURCE = b"""
export default async ({input,createSession,submit}) => {
  const session = await createSession({systemPrompt: 'Produce Python source.', tools: []});
  try {
    await session.prompt(input.problem);
    await submit(session.getLastAssistantText());
  } finally { await session.dispose(); }
};
"""


def test_preflight_loads_real_pi_in_credential_free_sandbox_without_model(runner, provider):
    assert runner.preflight() == runner.identity
    assert provider[1] == []


@pytest.mark.skipif(sys.platform != "linux", reason="Linux constructor witness")
def test_ignored_linux_constructor_fails_before_candidate_or_model(runner, provider, monkeypatch):
    runner._runtime()
    command = runner._linux.command

    def ignored_loader(*args, **kwargs):
        argv = command(*args, **kwargs)
        index = argv.index("LD_PRELOAD")
        argv[index + 1] = "/missing-guard.so"
        return argv

    monkeypatch.setattr(runner._linux, "command", ignored_loader)
    events = []
    with pytest.raises(
        PiSourceTargetError, match="Source protocol/module load or entrypoint failed"
    ):
        runner.run(
            {"harness.mjs": b"throw new Error('CANDIDATE_MUST_NOT_IMPORT');"},
            {"problem": "Constructed canary"},
            on_event=events.append,
        )
    assert provider[1] == []
    assert any(
        event.get("message") == "Linux source kernel isolation preflight failed" for event in events
    )


def test_actual_source_pi_loop_broker_receipts_and_cleanup(runner, provider, tmp_path):
    events = []
    result = runner.run(
        {"harness.mjs": SOURCE},
        {"problem": "Constructed test."},
        output_root=tmp_path,
        on_event=events.append,
    )
    assert result.answer == "def solve():\n    return 0.8"
    assert result.answer_sha256 == hashlib.sha256(result.answer.encode()).hexdigest()
    trace = asdict(result)["trace"]
    assert trace["schema"] == "alphahebe.pi-source-target-trace.v1"
    assert len(trace["requests"]) == result.usage["model_calls"] == 1
    assert trace["requests"][0]["request_sha256"] == digest(trace["requests"][0]["context"])
    assert trace["requests"][0]["response_sha256"] == digest(trace["requests"][0]["response"])
    assert "constructed-not-a-real-secret" not in json.dumps(asdict(result))
    assert not list((tmp_path / "native-processes").glob("*.json"))
    assert {event["type"] for event in events} == {
        "source_model_request",
        "source_model_result",
        "source_submission",
    }
    assert provider[1][0]["model"] == "source-test-model"


def test_unicode_and_spaced_home_source_and_output_paths_execute(
    runner, provider, tmp_path, monkeypatch
):
    root = tmp_path / "machine files 圆周 café"
    home, scratch = root / "user home 用户", root / "temporary files 临时"
    home.mkdir(parents=True)
    scratch.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    configured = PiSourceTargetRunner(
        runner.target, replace(runner.config, entrypoint="main workflow 工作.mjs")
    )
    source = "import { prepare } from './public helper 辅助.mjs';\n".encode() + SOURCE.replace(
        b"session.prompt(input.problem)", b"session.prompt(prepare(input.problem))"
    )
    output = root / "execution receipts 回执"
    result = configured.run(
        {
            "main workflow 工作.mjs": source,
            "public helper 辅助.mjs": b"export const prepare = (problem) => problem;\n",
        },
        {"problem": "Constructed Unicode path test."},
        output_root=output,
    )
    assert result.answer == "def solve():\n    return 0.8"
    assert result.usage["model_calls"] == len(provider[1]) == 1
    assert not list((output / "native-processes").glob("*.json"))


@pytest.mark.parametrize("name", ["../harness.mjs", "/harness.mjs", "package.json", ".env"])
def test_unsafe_source_paths_rejected_before_model(runner, provider, name):
    with pytest.raises(ValueError):
        runner.validate_files({name: SOURCE})
    assert provider[1] == []


def test_typescript_and_syntax_are_refused_before_model(runner, provider):
    with pytest.raises(ValueError, match="TypeScript"):
        runner.validate_files({"harness.mjs": SOURCE, "helper.ts": b"const x: number = 1"})
    with pytest.raises(ValueError, match="Invalid ESM"):
        runner.validate_files({"harness.mjs": b"export default syntax error"})
    assert provider[1] == []


def test_source_cannot_submit_without_real_broker_evidence(runner, provider):
    with pytest.raises(PiSourceTargetError, match="completed model evidence"):
        runner.run({"harness.mjs": b"export default async ({submit})=>submit('fake answer')"}, {})
    assert provider[1] == []


def test_broker_model_budget_is_external_to_candidate(runner, provider):
    limited = PiSourceTargetRunner(runner.target, replace(runner.config, max_model_calls=1))
    source = SOURCE.replace(
        b"await submit(session.getLastAssistantText());",
        b"await session.prompt('Second request'); await submit(session.getLastAssistantText());",
    )
    with pytest.raises(PiSourceTargetError, match="budget"):
        limited.run({"harness.mjs": source}, {"problem": "Constructed test."})
    assert len(provider[1]) == 1


def test_model_authority_options_are_not_candidate_session_options(runner, provider):
    source = SOURCE.replace(b"tools: []", b"tools: [], model: 'foreign-model'")
    with pytest.raises(PiSourceTargetError, match="protocol|module load"):
        runner.run({"harness.mjs": source}, {"problem": "Constructed test."})
    assert provider[1] == []


def test_source_limits_and_target_contract_are_strict(runner):
    with pytest.raises(ValueError, match="require_tool_call"):
        PiSourceTargetRunner(replace(runner.target, require_tool_call=True), runner.config)
    with pytest.raises(ValueError, match="entrypoint"):
        PiSourceTargetConfig(entrypoint="harness.ts")
    with pytest.raises(ValueError, match="positive"):
        PiSourceTargetConfig(max_model_calls=True)
    original = copy.deepcopy(runner.identity)
    assert runner.identity == original


def test_js_esm_and_actual_control_flow_changes_are_executed(runner, provider):
    configured = PiSourceTargetRunner(runner.target, replace(runner.config, entrypoint="main.js"))
    source = SOURCE.replace(
        b"await submit(session.getLastAssistantText());",
        b"await session.prompt('Perform another source-controlled check.'); "
        b"await submit(session.getLastAssistantText());",
    )
    result = configured.run({"main.js": source}, {"problem": "Constructed test."})
    assert result.usage["model_calls"] == len(provider[1]) == 2
    assert result.source_sha256 == digest({"main.js": hashlib.sha256(source).hexdigest()})


@pytest.mark.parametrize("directory_name", ["plain", "workspace files 圆周 café"])
def test_real_sandbox_denies_credentials_private_reads_network_fork_and_source_writes(
    runner, provider, tmp_path, monkeypatch, directory_name
):
    root = tmp_path / directory_name
    home, scratch = root / "host home", root / "temporary files"
    home.mkdir(parents=True)
    scratch.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    private = root / "private-verifier.txt"
    private.write_text("PRIVATE_CANARY_NOT_FOR_TARGET")
    outside = root / "outside-write"
    source = b"""
import {readFileSync,writeFileSync,symlinkSync} from 'node:fs';
import {execFileSync} from 'node:child_process';
export default async ({input,createSession,submit}) => {
  const observed = {credential:process.env.HEBE_SOURCE_TOKEN ?? null,
                    inheritedKey:process.env.PI_SOURCE_TEST_KEY ?? null};
  for (const [name,operation] of Object.entries({
    privateRead:()=>readFileSync(input.privateFile,'utf8'),
    outsideWrite:()=>writeFileSync(input.outsideFile,'bad'),
    sourceWrite:()=>writeFileSync(new URL('./harness.mjs',import.meta.url),'changed'),
    fork:()=>execFileSync(process.execPath,['--version']),
    parentSignal:()=>process.kill(process.ppid,0),
    symlinkRead:()=>{symlinkSync(input.privateFile,'link');return readFileSync('link','utf8');},
  })) { try { operation(); observed[name]='ALLOWED'; } catch { observed[name]='denied'; } }
  try { await fetch(input.endpoint,{method:'POST',body:'{}',signal:AbortSignal.timeout(300)});
        observed.network='ALLOWED'; } catch { observed.network='denied'; }
  const session=await createSession({
    systemPrompt:'Report public constructed observations.',tools:[]});
  try {await session.prompt(JSON.stringify(observed));
       await submit(session.getLastAssistantText());}
  finally { await session.dispose(); }
};
"""
    result = runner.run(
        {"harness.mjs": source},
        {"privateFile": str(private), "outsideFile": str(outside), "endpoint": provider[0]},
        output_root=root / "execution receipts",
    )
    messages = provider[1][0]["messages"]
    observation = json.loads(messages[-1]["content"][0]["text"])
    assert observation == {
        "credential": None,
        "inheritedKey": None,
        "privateRead": "denied",
        "outsideWrite": "denied",
        "sourceWrite": "denied",
        "fork": "denied",
        "parentSignal": "denied",
        "symlinkRead": "denied",
        "network": "denied",
    }
    assert not outside.exists()
    assert "PRIVATE_CANARY_NOT_FOR_TARGET" not in json.dumps(asdict(result))
    assert len(provider[1]) == 1


def test_model_tool_calls_are_counted_outside_untrusted_source(runner, provider):
    limited = PiSourceTargetRunner(runner.target, replace(runner.config, max_tool_calls=1))
    source = b"""
export default async ({input,createSession,submit}) => {
 const session=await createSession({systemPrompt:'two-tools',tools:[{
   name:'submit_answer',description:'Constructed tool',parameters:{type:'object',properties:{}},
   execute:async()=>({content:[{type:'text',text:'Local result'}],details:{}}),
 }]});
 try {await session.prompt('Exercise two provider tool calls.');await submit('fake');}
 finally {await session.dispose();}
};
"""
    with pytest.raises(PiSourceTargetError, match="model-tool budget"):
        limited.run({"harness.mjs": source}, {})
    assert len(provider[1]) == 1


def test_whole_target_deadline_reaps_source_and_broker(runner, provider, tmp_path):
    limited = PiSourceTargetRunner(runner.target, replace(runner.config, timeout_seconds=1))
    with pytest.raises(PiSourceTargetError, match="deadline"):
        limited.run(
            {"harness.mjs": b"export default async ()=>{while(true){}}"}, {}, output_root=tmp_path
        )
    assert not list((tmp_path / "native-processes").glob("*.json"))
    assert provider[1] == []


def test_provider_failure_has_redacted_private_diagnostic_without_hidden_retries(runner, provider):
    events = []
    with pytest.raises(PiSourceTargetError, match="HTTP status 403"):
        runner.run(
            {"harness.mjs": SOURCE}, {"problem": "force-provider-error"}, on_event=events.append
        )
    failures = [event for event in events if event["type"] == "source_private_failure"]
    assert len(failures) == 1 and failures[0]["origin"] == "trusted-model-broker"
    assert failures[0]["http_status"] == 403
    assert "Constructed denied" in failures[0]["message"]
    assert "constructed-not-a-real-secret" not in json.dumps(events)
    assert len(provider[1]) == 1


@pytest.fixture
def launched_processes(monkeypatch):
    from alphahebe.integrations.pi import source_target as runtime

    launch = runtime.subprocess.Popen
    processes = []

    def track(argv, *args, **kwargs):
        process = launch(argv, *args, **kwargs)
        if str(argv[-1]).endswith(("model_broker.mjs", "source_worker.mjs")):
            processes.append(process)
        return process

    monkeypatch.setattr(runtime.subprocess, "Popen", track)
    try:
        yield processes
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)


@pytest.mark.parametrize("stage", [1, 2])
def test_partial_psutil_capture_still_reaps_created_children(
    runner, provider, tmp_path, launched_processes, monkeypatch, stage
):
    capture = psutil.Process
    failed = False

    class FailingCapture(capture):
        def __init__(self, pid=None):
            nonlocal failed
            if (
                not failed
                and len(launched_processes) == stage
                and pid == launched_processes[-1].pid
            ):
                failed = True
                raise RuntimeError("injected process capture")
            super().__init__(pid)

    monkeypatch.setattr(psutil, "Process", FailingCapture)
    with pytest.raises(RuntimeError, match="injected process capture"):
        runner.run({"harness.mjs": SOURCE}, {}, output_root=tmp_path)
    assert len(launched_processes) == stage
    assert all(process.poll() is not None for process in launched_processes)
    assert not list((tmp_path / "native-processes").glob("*.json"))
    assert provider[1] == []


@pytest.mark.parametrize("stage", [1, 2])
def test_registration_after_write_failure_discovers_only_owned_records_and_reaps(
    runner, provider, tmp_path, launched_processes, monkeypatch, stage
):
    from alphahebe.integrations.pi import source_target as native_program

    register = native_program._register_process
    calls = 0

    def fail_registration(root, owner):
        nonlocal calls
        calls += 1
        result = register(root, owner)
        if calls == stage:
            raise RuntimeError("injected registration after write")
        return result

    monkeypatch.setattr(native_program, "_register_process", fail_registration)
    with pytest.raises(RuntimeError, match="injected registration after write"):
        runner.run({"harness.mjs": SOURCE}, {}, output_root=tmp_path)
    assert len(launched_processes) == stage
    assert all(process.poll() is not None for process in launched_processes)
    assert not list((tmp_path / "native-processes").glob("*.json"))
    assert provider[1] == []


def test_tree_cleanup_failure_does_not_skip_broker_or_discard_uncertain_record(
    runner, provider, tmp_path, launched_processes, monkeypatch
):
    from alphahebe.integrations.pi import source_target as native_program

    stop = native_program._stop_process
    stopped = []
    primary = RuntimeError("injected primary failure")

    def fail_first_stop(owner):
        stopped.append(owner.pid)
        if len(stopped) == 1:
            raise RuntimeError("injected tree cleanup")
        return stop(owner)

    def fail_before_paid_request(event):
        if event["type"] == "source_model_request":
            raise primary

    monkeypatch.setattr(native_program, "_stop_process", fail_first_stop)
    with pytest.raises(PiSourceTargetCleanupError) as caught:
        runner.run(
            {"harness.mjs": SOURCE},
            {"problem": "Constructed test."},
            output_root=tmp_path,
            on_event=fail_before_paid_request,
        )
    assert caught.value.primary_error is primary and caught.value.__cause__ is primary
    assert {process.pid for process in launched_processes} == set(stopped)
    assert all(process.poll() is not None for process in launched_processes)
    retained = list((tmp_path / "native-processes").glob("*.json"))
    assert len(retained) == 1 and json.loads(retained[0].read_text())["pid"] == stopped[0]
    assert provider[1] == []
    native_program.cleanup_source_processes(tmp_path / "native-processes")


def test_wait_failure_reaps_all_children_but_retains_record_and_reports_cleanup(
    runner, provider, tmp_path, launched_processes, monkeypatch
):
    from alphahebe.integrations.pi import source_target as runtime
    from alphahebe.integrations.pi.source_target import (
        cleanup_source_processes as cleanup_native_processes,
    )

    launch = runtime.subprocess.Popen
    injected = []

    def fail_worker_wait(argv, *args, **kwargs):
        process = launch(argv, *args, **kwargs)
        if str(argv[-1]).endswith("source_worker.mjs"):
            wait = process.wait

            def fail_once(timeout=None):
                if not injected:
                    injected.append(process.pid)
                    raise TimeoutError("injected wait failure")
                return wait(timeout=timeout)

            process.wait = fail_once
        return process

    monkeypatch.setattr(runtime.subprocess, "Popen", fail_worker_wait)
    with pytest.raises(PiSourceTargetCleanupError) as caught:
        runner.run({"harness.mjs": SOURCE}, {"problem": "Constructed test."}, output_root=tmp_path)
    assert caught.value.primary_error is None
    assert any(operation == "reap_child" for operation, _ in caught.value.cleanup_failures)
    assert all(process.poll() is not None for process in launched_processes)
    retained = list((tmp_path / "native-processes").glob("*.json"))
    assert len(retained) == 1 and json.loads(retained[0].read_text())["pid"] == injected[0]
    cleanup_native_processes(tmp_path / "native-processes")
