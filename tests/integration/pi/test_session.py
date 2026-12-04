"""Synthetic transport fixture exercising the actual Pi SDK when installed."""

from __future__ import annotations

import base64
import json
import os
import select
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from alphahebe.integrations.pi import (
    PiOptimizerConfig,
    PiOptimizerSession,
    PiSessionError,
    PiSessionInterrupted,
)
from alphahebe.integrations.pi.checkpoint import same_json
from alphahebe.optimization.lifecycle.contracts.session import (
    OptimizerSessionInterrupted,
    OptimizerTool,
)
from alphahebe.optimization.skills import SkillBundle, load_skill
from alphahebe.runs.search_journal import SearchJournal


@pytest.mark.parametrize(
    "left,right,expected",
    [
        ({"nested": [1.0, 0.0, -2.0]}, {"nested": [1, 0, -2]}, True),
        ({"nested": [True]}, {"nested": [1]}, False),
        ({"nested": [False]}, {"nested": [0.0]}, False),
        ({"score": 1.01}, {"score": 1}, False),
        ({"score": 9007199254740993}, {"score": 9007199254740992.0}, False),
        ({"score": "1"}, {"score": 1}, False),
        ([None], [0], False),
    ],
)
def test_json_number_roundtrip_does_not_hide_changed_feedback(left, right, expected):
    assert same_json(left, right) is expected
    assert same_json(right, left) is expected


def test_nonfinite_checkpoint_numbers_are_refused():
    with pytest.raises(ValueError):
        same_json({"score": float("nan")}, {"score": float("nan")})


def test_config_requires_explicit_auth_and_rejects_credential_urls():
    with pytest.raises(ValueError, match="exactly one"):
        PiOptimizerConfig(provider="openai", model="example")
    with pytest.raises(ValueError, match="without credentials"):
        PiOptimizerConfig(
            provider="local",
            model="example",
            api_key_env="TEST_KEY",
            base_url="https://u:p@test/v1",
        )
    with pytest.raises(ValueError, match="builtin openai-codex"):
        PiOptimizerConfig(provider="other", model="example", codex_auth_file=Path("auth.json"))
    with pytest.raises(ValueError, match="overrides require a custom"):
        PiOptimizerConfig(
            provider="openai-codex", model="example", api_key_env="KEY", max_tokens=100
        )


@pytest.mark.parametrize(
    "api", ["builtin", "openai-responses", "anthropic-messages", "openai-codex-responses"]
)
def test_api_override_without_custom_endpoint_is_refused(api):
    with pytest.raises(ValueError, match="api overrides require a custom base_url"):
        PiOptimizerConfig(provider="openai-codex", model="fixture", api_key_env="KEY", api=api)


def test_default_api_value_preserves_builtin_registered_api_selection():
    config = PiOptimizerConfig(provider="openai-codex", model="fixture", api_key_env="KEY")
    assert config.api == "openai-completions"
    assert PiOptimizerSession(config).identity["api"] == "builtin"


@pytest.mark.parametrize(
    "options",
    [
        {"temperature": -0.1},
        {"temperature": 2.1},
        {"temperature": float("nan")},
        {"temperature": True},
        {"temperature": "0.7"},
        {"top_p": 0},
        {"top_p": 1.1},
        {"top_p": float("inf")},
        {"top_p": True},
        {"generation_seed": -1},
        {"generation_seed": 1.0},
        {"generation_seed": True},
        {"generation_seed": 2**53},
    ],
)
def test_invalid_sampling_is_refused_before_runtime(options):
    with pytest.raises(ValueError):
        PiOptimizerConfig(
            provider="custom",
            model="fixture",
            api_key_env="KEY",
            base_url="http://localhost/v1",
            **options,
        )


@pytest.mark.parametrize("options", [{"temperature": 0}, {"top_p": 0.9}, {"generation_seed": 0}])
@pytest.mark.parametrize("endpoint", ["builtin", "anthropic-messages"])
def test_sampling_overrides_require_a_supported_custom_endpoint(options, endpoint):
    binding = (
        {"provider": "openai-codex"}
        if endpoint == "builtin"
        else {"provider": "custom", "base_url": "http://localhost", "api": endpoint}
    )
    with pytest.raises(ValueError, match="Sampling overrides require a custom"):
        PiOptimizerConfig(model="fixture", api_key_env="KEY", **binding, **options)


@pytest.mark.parametrize(
    "proxy",
    [
        "",
        123,
        "socks5://localhost:1",
        "http://user:secret@localhost:1",
        "http://localhost:1/path",
        "http://localhost:1?token=secret",
        "http://localhost:1#secret",
        "http://localhost:99999",
    ],
)
def test_proxy_configuration_rejects_credentials_and_non_origins(proxy):
    with pytest.raises(ValueError, match="http_proxy"):
        PiOptimizerConfig(provider="fixture", model="fixture", api_key_env="KEY", http_proxy=proxy)


@pytest.mark.parametrize("userinfo", [":synthetic-password@", ":@", "@", "user@", "user:pass@"])
def test_config_refuses_all_url_userinfo_before_it_can_enter_session_identity(userinfo):
    with pytest.raises(ValueError, match="without credentials"):
        PiOptimizerConfig(
            provider="local",
            model="example",
            api_key_env="TEST_KEY",
            base_url=f"http://{userinfo}localhost:1/v1",
        )


@pytest.mark.parametrize(
    "options",
    [
        {"auto_compaction": 1},
        {"auto_compaction": True, "max_request_bytes": True},
        {"auto_compaction": True, "max_request_bytes": 0},
        {"max_request_bytes": 1000},
        {"compaction_keep_recent_tokens": False},
        {"require_tool_call": 1},
        {"require_tool_call": "true"},
    ],
)
def test_invalid_context_policy_is_refused_before_runtime(options):
    with pytest.raises(ValueError):
        PiOptimizerConfig(provider="fixture", model="example", api_key_env="KEY", **options)


def test_request_byte_guard_blocks_transport(real_pi, model_server, monkeypatch):
    url, requests, _ = model_server
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    session = _durable_fixture_session(real_pi, url, auto_compaction=True, max_request_bytes=100)
    snapshots, events = [], []
    with pytest.raises(PiSessionError):
        session.run_durable(
            "An input that cannot fit this deliberately tiny policy.",
            system_prompt="Only controller tools.",
            skills=[],
            tools=[],
            on_checkpoint=snapshots.append,
            on_event=events.append,
        )
    assert not requests
    assert any(e["type"] == "request_size" and e["bytes"] > 100 for e in events)
    assert snapshots[-1]["phase"] == "running"


@pytest.mark.parametrize("rounds", [3, 9])
def test_native_compaction_is_restored_without_repeating_tools(
    real_pi, model_server, monkeypatch, rounds
):
    url, requests, control = model_server
    control["mode"] = "compaction"
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    session = _durable_fixture_session(
        real_pi,
        url,
        auto_compaction=True,
        max_request_bytes=30000,
        compaction_keep_recent_tokens=1000,
    )
    executed, snapshots, events = [], [], []

    def read_evidence(args):
        executed.append(args)
        control["completed_tools"] = len(executed)
        return {"evidence": "synthetic-data-" * 860}

    tool = OptimizerTool(
        "read_evidence",
        "Read evidence",
        {"type": "object"},
        read_evidence,
    )

    def save(snapshot):
        snapshots.append(json.loads(json.dumps(snapshot)))
        if any(e.get("type") == "compaction" for e in snapshot.get("pi_entries", [])):
            raise RuntimeError("Interrupt after saving native compaction")

    with pytest.raises(PiSessionError, match="RuntimeError"):
        session.run_durable(
            "Inspect evidence.",
            system_prompt="Only controller tools.",
            skills=[],
            tools=[tool],
            on_checkpoint=save,
            on_event=events.append,
        )
    saved = snapshots[-1]
    assert len(executed) == 3
    assert any(e.get("type") == "compaction" for e in saved["pi_entries"])
    assert any(e["type"] == "request_size" and e["bytes"] > 30000 for e in events)
    context_events = [e for e in events if e["type"] == "context_snapshot"]
    assert context_events and all("entries" not in e for e in context_events)
    assert all(e["entry_count"] > 0 and len(e["sha256"]) == 64 for e in context_events)
    before = len(requests)
    control["tool_rounds"] = rounds
    try:
        result = session.run_durable(
            "Inspect evidence.",
            system_prompt="Only controller tools.",
            skills=[],
            tools=[tool],
            checkpoint=saved,
            on_checkpoint=snapshots.append,
            on_event=events.append,
        )
    except PiSessionError:
        pytest.fail(str([e for e in events if e["type"] == "error"]))
    assert "Controller evidence" in result.text
    assert len(executed) == rounds
    if rounds == 3:
        assert len(requests) == before + 1
    else:
        assert sum(e["type"] == "context_recovery" for e in events) >= 2
    assert len(json.dumps(requests[-1]).encode()) < 30000
    assert len([m for m in saved["messages"] if m["role"] == "toolResult"]) == 3
    assert len([m for m in requests[-1]["messages"] if m["role"] == "tool"]) < 3
    assert result.usage["compaction_model_calls"] >= (2 if rounds > 3 else 1)


@pytest.mark.parametrize("rounds,irreducible_summary", [(3, False), (9, False), (3, True)])
def test_legacy_long_context_compacts_after_restore(
    real_pi, model_server, monkeypatch, rounds, irreducible_summary
):
    url, requests, control = model_server
    control["mode"] = "compaction"
    control["tool_rounds"] = rounds
    if irreducible_summary:
        control["summary_text"] = "irreducible-context-" * 2000
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    session = _durable_fixture_session(
        real_pi,
        url,
        auto_compaction=True,
        max_request_bytes=30000,
        compaction_keep_recent_tokens=1000,
    )
    snapshots, executed, events = [], [], []

    def read_evidence(args):
        executed.append(args)
        control["completed_tools"] = len(executed)
        return {"evidence": "synthetic-data-" * 860}

    tool = OptimizerTool(
        "read_evidence",
        "Read evidence",
        {"type": "object"},
        read_evidence,
    )

    def save(snapshot):
        snapshots.append(json.loads(json.dumps(snapshot)))
        if len([m for m in snapshot["messages"] if m["role"] == "toolResult"]) == 3:
            raise RuntimeError("Stop before legacy long-context recovery")

    with pytest.raises(PiSessionError, match="RuntimeError"):
        session.run_durable(
            "Inspect evidence.",
            system_prompt="Only controller tools.",
            skills=[],
            tools=[tool],
            on_checkpoint=save,
        )
    saved = snapshots[-1]
    saved.pop("pi_entries", None)
    saved.pop("pi_entries_message_count", None)
    kwargs = dict(
        system_prompt="Only controller tools.",
        skills=[],
        tools=[tool],
        checkpoint=saved,
        on_checkpoint=snapshots.append,
        on_event=events.append,
    )
    if irreducible_summary:
        with pytest.raises(PiSessionError):
            session.run_durable("Inspect evidence.", **kwargs)
        assert len(executed) == 3
        assert sum(e["type"] == "context_recovery" for e in events) == 1
        return
    result = session.run_durable(
        "Inspect evidence.",
        system_prompt="Only controller tools.",
        skills=[],
        tools=[tool],
        checkpoint=saved,
        on_checkpoint=snapshots.append,
        on_event=events.append,
    )
    assert "Controller evidence" in result.text
    assert len(executed) == rounds
    assert result.usage["compaction_model_calls"] >= (2 if rounds > 3 else 1)
    assert sum(e["type"] == "context_recovery" for e in events) >= (2 if rounds > 3 else 1)
    assert any(e["type"] == "request_size" and e["bytes"] > 30000 for e in events)
    assert len(json.dumps(requests[-1]).encode()) < 30000


def test_codex_token_is_read_only_and_must_cover_deadline(tmp_path):
    claims = base64.urlsafe_b64encode(json.dumps({"exp": time.time() + 5000}).encode()).decode()
    token = f"header.{claims}.signature"
    auth = tmp_path / "auth.json"
    content = json.dumps({"tokens": {"access_token": token, "refresh_token": "never-copied"}})
    auth.write_text(content)
    config = PiOptimizerConfig(provider="openai-codex", model="example", codex_auth_file=auth)
    assert PiOptimizerSession(config)._credential() == token
    assert auth.read_text() == content
    too_long = PiOptimizerConfig(
        provider="openai-codex", model="example", codex_auth_file=auth, timeout_seconds=6000
    )
    with pytest.raises(PiSessionError, match="expires before"):
        PiOptimizerSession(too_long)._credential()


def test_preflight_checks_runtime_and_auth_without_sdk_launch_or_secret_return(
    tmp_path, monkeypatch
):
    from alphahebe.integrations.pi import session as module

    (tmp_path / "package.json").write_text(
        json.dumps({"name": "@earendil-works/pi-coding-agent", "version": "1.5.0"})
    )
    monkeypatch.setenv("PREFLIGHT_KEY", "synthetic-preflight-secret")
    session = PiOptimizerSession(
        PiOptimizerConfig(
            provider="fixture",
            model="fixture",
            sdk_path=tmp_path,
            node=sys.executable,
            api_key_env="PREFLIGHT_KEY",
        )
    )
    monkeypatch.setattr(
        module.subprocess, "Popen", lambda *a, **k: pytest.fail("No process launch")
    )
    monkeypatch.setattr(
        module.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, "v22.19.0\n", ""),
    )
    assert session.preflight() == session.identity
    assert "synthetic-preflight-secret" not in json.dumps(session.preflight())
    monkeypatch.delenv("PREFLIGHT_KEY")
    with pytest.raises(PiSessionError, match="Missing credential"):
        session.preflight()
    monkeypatch.setattr(module.shutil, "which", lambda _: None)
    with pytest.raises(PiSessionError, match="Node.js is unavailable"):
        session.preflight()
    (tmp_path / "package.json").write_text(
        json.dumps({"name": "@earendil-works/pi-coding-agent", "version": "0.0.0"})
    )
    with pytest.raises(PiSessionError, match="exactly"):
        session.preflight()


@pytest.mark.parametrize("version", ["v18.20.8", "v22.18.0", "Python 3.12", "v22.19.0-rc.1"])
def test_old_or_non_node_runtime_rejected_before_sdk_or_credentials(version, monkeypatch):
    from alphahebe.integrations.pi import session as module

    monkeypatch.setattr(module.shutil, "which", lambda _: "/explicit/node")

    def version_probe(argv, **kwargs):
        assert argv == ["/explicit/node", "--version"]
        assert kwargs["env"] == {"PATH": os.defpath}
        assert kwargs["timeout"] == 10
        return subprocess.CompletedProcess(argv, 0, version, "")

    monkeypatch.setattr(module.subprocess, "run", version_probe)
    session = PiOptimizerSession(
        PiOptimizerConfig(provider="fixture", model="fixture", api_key_env="MISSING_KEY")
    )
    with pytest.raises(PiSessionError, match="Node.js >=22.19.0"):
        session.run("task", system_prompt="system", skills=[], tools=[])


def test_bridge_content_change_invalidates_resume_before_model_call(tmp_path, monkeypatch):
    from alphahebe.integrations.pi import session as implementation

    monkeypatch.setattr(implementation, "_MODULE_DIR", tmp_path)
    (tmp_path / "bridge.mjs").write_text("// synthetic bridge revision one\n")
    (tmp_path / "auth.mjs").write_text("// synthetic auth revision one\n")
    (tmp_path / "model_runtime.mjs").write_text("// synthetic model runtime revision one\n")
    (tmp_path / "codex_stream.mjs").write_text("// synthetic stream revision one\n")
    (tmp_path / "pnpm-lock.yaml").write_text("lockfileVersion: '9.0'\n")
    session = PiOptimizerSession(
        PiOptimizerConfig(provider="local", model="fixture", api_key_env="UNUSED_KEY")
    )
    original = session.identity
    SearchJournal(tmp_path / "journal.json", {"session": original})
    (tmp_path / "bridge.mjs").write_text("// synthetic bridge revision two\n")
    changed = session.identity
    assert changed["bridge_sha256"] != original["bridge_sha256"]
    assert changed["runtime_lock_sha256"] == original["runtime_lock_sha256"]
    assert changed["auth_bridge_sha256"] == original["auth_bridge_sha256"]
    assert changed["model_runtime_sha256"] == original["model_runtime_sha256"]
    with pytest.raises(ValueError, match="identity changed"):
        SearchJournal(tmp_path / "journal.json", {"session": changed}, resume=True)
    (tmp_path / "auth.mjs").write_text("// changed auth adapter\n")
    assert session.identity["auth_bridge_sha256"] != original["auth_bridge_sha256"]
    (tmp_path / "model_runtime.mjs").write_text("// changed model runtime\n")
    assert session.identity["model_runtime_sha256"] != original["model_runtime_sha256"]
    (tmp_path / "codex_stream.mjs").write_text("// changed stream adapter\n")
    assert session.identity["codex_stream_sha256"] != original["codex_stream_sha256"]
    with pytest.raises(ValueError, match="identity changed"):
        SearchJournal(tmp_path / "journal.json", {"session": session.identity}, resume=True)


def test_skill_tampering_and_builtin_tools_rejected_before_launch():
    session = PiOptimizerSession(
        PiOptimizerConfig(provider="example", model="example", api_key_env="MISSING_KEY")
    )
    with pytest.raises(ValueError, match="digest mismatch"):
        session.run(
            "task", system_prompt="system", skills=[SkillBundle("skill", "edited", "bad")], tools=[]
        )
    tool = OptimizerTool("bash", "unbounded", {"type": "object"}, lambda _: {})
    with pytest.raises(ValueError, match="Builtin"):
        session.run("task", system_prompt="system", skills=[], tools=[tool])


@pytest.fixture
def real_pi():
    sdk = Path(
        os.environ.get(
            "ALPHAHEBE_TEST_PI_SDK",
            Path(__file__).parents[3]
            / "alphahebe/integrations/pi/node_modules/@earendil-works/pi-coding-agent",
        )
    )
    node = shutil.which(os.environ.get("ALPHAHEBE_TEST_NODE") or "node")
    if not node or not (sdk / "package.json").is_file():
        pytest.skip(
            "Install pinned Pi SDK and set ALPHAHEBE_TEST_NODE to run real SDK transport tests"
        )
    return node, sdk


def test_builtin_codex_resolves_access_only_oauth_without_refresh(real_pi, tmp_path):
    node, sdk = real_pi
    adapter = files("alphahebe.integrations.pi").joinpath("auth.mjs")
    script = """
      import { pathToFileURL } from 'node:url';
      const { readOnlyCodexCredentials } = await import(pathToFileURL(process.argv[1]));
      const { ModelRuntime } = await import(pathToFileURL(process.argv[2] + '/dist/index.js'));
      const payload = JSON.stringify({exp: Date.now()/1000 + 3600});
      const claims = Buffer.from(payload).toString('base64url');
      const token = `header.${claims}.signature`;
      const credentials = readOnlyCodexCredentials(token);
      const entry = await credentials.read('openai-codex');
      if ('refresh' in entry) throw new Error('Refresh token must not exist');
      let mutationsRejected = 0;
      for (const operation of ['modify', 'delete']) {
        try { await credentials[operation]('openai-codex'); }
        catch { mutationsRejected++; }
      }
      const runtime = await ModelRuntime.create({credentials, modelsPath: null,
        allowModelNetwork: false, refreshOnCreate: false});
      const result = await runtime.getAuth('openai-codex');
      console.log(JSON.stringify({resolved:result?.auth.apiKey === token, mutationsRejected}));
    """
    completed = subprocess.run(
        [node, "--input-type=module", "-e", script, str(adapter), str(sdk)],
        env={"PATH": str(Path(node).parent), "HOME": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    assert json.loads(completed.stdout) == {"resolved": True, "mutationsRejected": 2}


@pytest.fixture
def codex_transport(real_pi, tmp_path, monkeypatch):
    """Real Pi/Codex transport, synthetic credentials, no external network."""
    from alphahebe.integrations.pi import session as runtime

    node, sdk = real_pi
    claims = base64.urlsafe_b64encode(
        json.dumps(
            {
                "exp": time.time() + 5000,
                "https://api.openai.com/auth": {"chatgpt_account_id": "synthetic-account"},
            }
        ).encode()
    ).decode()
    auth = tmp_path / "codex-auth.json"
    auth.write_text(json.dumps({"tokens": {"access_token": f"header.{claims}.signature"}}))
    requests = tmp_path / "requests.jsonl"
    control = tmp_path / "control.json"
    control.write_text("{}")
    hook = tmp_path / "synthetic-codex.mjs"
    hook.write_text(
        "import {appendFileSync, readFileSync} from 'node:fs';\n"
        "import {zstdDecompressSync} from 'node:zlib';\n"
        f"const requests = {json.dumps(str(requests))};\n"
        f"const control = {json.dumps(str(control))};\n"
        """
        globalThis.fetch = async (url, options) => {
          if (String(url) !== 'https://chatgpt.com/backend-api/codex/responses') {
            throw new Error('Unexpected external request in offline fixture');
          }
          const headers = new Headers(options.headers);
          const body = JSON.parse(headers.get('content-encoding') === 'zstd'
            ? zstdDecompressSync(options.body).toString() : options.body);
          appendFileSync(requests, JSON.stringify({body,
            oauth: headers.get('authorization') === `Bearer ${process.env.HEBE_PI_API_KEY}`,
            account: headers.get('chatgpt-account-id'),
          }) + '\\n');
          const {status, mode} = JSON.parse(readFileSync(control, 'utf8'));
          if (status) return new Response(JSON.stringify({error: {message: 'Synthetic denial'}}),
            {status, headers: {'Content-Type': 'application/json'}});
          const answered = body.input.some(item => item.type === 'function_call_output');
          const reminded = JSON.stringify(body.input).includes(
            'Your previous assistant text did not call an authorized tool.');
          const textOnly = answered || mode === 'text_only' ||
            (mode === 'text_then_tool' && !reminded);
          const item = textOnly
            ? {id: 'msg_fixture', type: 'message', role: 'assistant', status: 'completed',
                content: [{type: 'output_text', text: 'Synthetic completed answer.',
                  annotations: []}]}
            : {id: 'fc_fixture', type: 'function_call', call_id: 'call_fixture',
                name: 'read_evidence', arguments: '{"candidate":"c0"}', status: 'completed'};
          const events = [
            {type: 'response.output_item.added', output_index: 0,
              item: textOnly ? {...item, content: []} : {...item, arguments: ''}},
            ...(textOnly ? [{type: 'response.content_part.added', output_index: 0,
              content_index: 0, part: {type: 'output_text', text: '', annotations: []}},
              {type: 'response.output_text.delta', output_index: 0, content_index: 0,
                delta: item.content[0].text}] : []),
            {type: 'response.output_item.done', output_index: 0, item},
            {type: 'response.completed', response: {id: 'resp_fixture', status: 'completed',
              output: [item], usage: {input_tokens: 10, output_tokens: 5, total_tokens: 15}}},
          ];
          return new Response(events.map(event => `data: ${JSON.stringify(event)}\\n\\n`).join(''),
            {headers: {'Content-Type': 'text/event-stream'}});
        };
        """
    )
    original_popen = runtime.subprocess.Popen

    def intercept(argv, **kwargs):
        if len(argv) == 2 and argv[1].endswith("bridge.mjs"):
            argv = [argv[0], "--import", str(hook), argv[1]]
        return original_popen(argv, **kwargs)

    monkeypatch.setattr(runtime.subprocess, "Popen", intercept)

    def make_session(*, model="gpt-6-luna", thinking="medium", **options):
        return PiOptimizerSession(
            PiOptimizerConfig(
                provider="openai-codex",
                model=model,
                node=node,
                sdk_path=sdk,
                codex_auth_file=auth,
                thinking_level=thinking,
                timeout_seconds=30,
                **options,
            )
        )

    return make_session, auth, requests, control


@pytest.mark.parametrize(
    "thinking,effort",
    [
        ("off", "none"),
        ("minimal", "low"),
        ("low", "low"),
        ("medium", "medium"),
        ("high", "high"),
        ("xhigh", "xhigh"),
    ],
)
def test_codex_luna_uses_exact_model_oauth_tools_and_durable_history(
    codex_transport, thinking, effort
):
    make_session, auth, requests, _ = codex_transport
    session = make_session(thinking=thinking)
    original_auth = auth.read_bytes()
    effects, snapshots = [], []
    tool = OptimizerTool(
        "read_evidence",
        "Read public evidence",
        {"type": "object"},
        lambda args: effects.append(args) or {"score": 0.5},
    )
    result = session.run_durable(
        "Inspect public evidence.",
        system_prompt="Use only authorized tools.",
        skills=[],
        tools=[tool],
        on_checkpoint=snapshots.append,
    )
    calls = [json.loads(line) for line in requests.read_text().splitlines()]
    assert len(calls) == 2
    assert all(call["oauth"] and call["account"] == "synthetic-account" for call in calls)
    assert all(call["body"]["model"] == "gpt-6-luna" for call in calls)
    assert all(call["body"]["reasoning"]["effort"] == effort for call in calls)
    declarations = [
        item for item in calls[0]["body"]["input"] if item.get("type") == "additional_tools"
    ]
    assert [tool["name"] for item in declarations for tool in item["tools"]] == ["read_evidence"]
    assert effects == [{"candidate": "c0"}]
    assert result.text == "Synthetic completed answer."
    assert result.identity["model"] == "gpt-6-luna"
    assert result.usage["reported_cost"] >= 0
    assert result.usage["cost_basis"] == "sdk_catalog_estimate"
    assert auth.read_bytes() == original_auth
    token = json.loads(original_auth)["tokens"]["access_token"]
    assert token not in json.dumps(snapshots)
    assert snapshots[-1]["phase"] == "completed"
    # Completed replay needs neither new model calls nor live credentials.
    auth.unlink()
    restored = session.run_durable(
        "Inspect public evidence.",
        system_prompt="Use only authorized tools.",
        skills=[],
        tools=[tool],
        on_checkpoint=snapshots.append,
        checkpoint=snapshots[-1],
    )
    assert restored.text == result.text
    assert len(requests.read_text().splitlines()) == 2
    assert effects == [{"candidate": "c0"}]


def test_codex_unknown_model_fails_without_transport(codex_transport):
    model, thinking = "gpt-6-luan", "medium"
    make_session, auth, requests, _ = codex_transport
    original_auth = auth.read_bytes()
    events = []
    with pytest.raises(PiSessionError):
        make_session(model=model, thinking=thinking).run(
            "Inspect",
            system_prompt="Only authorized tools.",
            skills=[],
            tools=[],
            on_event=events.append,
        )
    assert not requests.exists()
    expected = "Unknown explicit Pi model" if model != "gpt-6-luna" else "silently clamp"
    assert any(expected in event.get("message", "") for event in events)
    assert auth.read_bytes() == original_auth


def test_codex_entitlement_failure_is_not_a_success_or_model_fallback(codex_transport):
    make_session, auth, requests, control = codex_transport
    original_auth = auth.read_bytes()
    control.write_text('{"status":403}')
    events = []
    with pytest.raises(PiSessionError) as caught:
        make_session().run(
            "Inspect",
            system_prompt="Only authorized tools.",
            skills=[],
            tools=[],
            on_event=events.append,
        )
    assert not isinstance(caught.value, PiSessionInterrupted)
    assert len(requests.read_text().splitlines()) == 1
    assert not any(event["type"] == "result" for event in events)
    assert auth.read_bytes() == original_auth


@pytest.fixture
def model_server():
    requests = []
    control = {"mode": "success"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            if control["mode"] in {"error", "transient_error", "configuration_error"}:
                self.send_response(
                    {"error": 401, "transient_error": 503, "configuration_error": 400}[
                        control["mode"]
                    ]
                )
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    json.dumps(
                        {
                            "error": {
                                "message": control.get("error_message", "denied synthetic-secret")
                            }
                        }
                    ).encode()
                )
                return
            if control["mode"] == "stall":
                time.sleep(2)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if self.path.endswith("/responses"):
                item = {
                    "id": "msg_fixture",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {"type": "output_text", "text": "Synthetic answer.", "annotations": []}
                    ],
                }
                events = [
                    {
                        "type": "response.output_item.added",
                        "output_index": 0,
                        "item": {**item, "content": []},
                    },
                    {
                        "type": "response.content_part.added",
                        "output_index": 0,
                        "content_index": 0,
                        "part": {"type": "output_text", "text": "", "annotations": []},
                    },
                    {
                        "type": "response.output_text.delta",
                        "output_index": 0,
                        "content_index": 0,
                        "delta": "Synthetic answer.",
                    },
                    {"type": "response.output_item.done", "output_index": 0, "item": item},
                    {
                        "type": "response.completed",
                        "response": {
                            "id": "response_fixture",
                            "status": "completed",
                            "output": [item],
                            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
                        },
                    },
                ]
                for event in events:
                    self.wfile.write(("data: " + json.dumps(event) + "\n\n").encode())
                self.wfile.flush()
                return
            has_result = any(message.get("role") == "tool" for message in request["messages"])
            if control["mode"] == "compaction":
                # A request can arrive just before checkpoint interruption and
                # never yield a committed tool call. Count actual tool effects,
                # not HTTP requests, when deciding this synthetic task is done.
                has_result = not request.get("tools") or control.get(
                    "completed_tools", 0
                ) >= control.get("tool_rounds", 3)
            text_only = control["mode"] in {"text_only", "length"} or (
                control["mode"] == "text_then_tool"
                and (len(requests) == 1 or not request.get("tools"))
            )
            if has_result or text_only:
                delta = {"content": "Controller evidence confirms the candidate was evaluated."}
                if control["mode"] == "compaction" and not request.get("tools"):
                    delta["content"] = control.get("summary_text", delta["content"])
                reason = "length" if control["mode"] == "length" else "stop"
            else:
                delta = {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": (
                                f"call_test_{len([r for r in requests if r.get('tools')])}"
                                if control["mode"] == "compaction"
                                else "call_test_1"
                            ),
                            "type": "function",
                            "function": {
                                "name": "read_evidence",
                                "arguments": json.dumps(
                                    control.get("arguments", {"candidate": "c0"})
                                ),
                            },
                        }
                    ]
                }
                if control["mode"] == "two_tools":
                    delta["tool_calls"].append(
                        {
                            "index": 1,
                            "id": "call_test_2",
                            "type": "function",
                            "function": {
                                "name": "read_evidence",
                                "arguments": '{"candidate":"c1"}',
                            },
                        }
                    )
                reason = "tool_calls"
            chunk = {
                "id": "synthetic",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "synthetic",
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
            self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
            chunk["choices"] = [{"index": 0, "delta": {}, "finish_reason": reason}]
            chunk["usage"] = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
            self.wfile.write(("data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n").encode())
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", requests, control
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def required_tool_transport(real_pi, model_server, monkeypatch):
    node, sdk = real_pi
    url, requests, control = model_server
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    session = PiOptimizerSession(
        PiOptimizerConfig(
            provider="synthetic-test",
            model="synthetic",
            node=node,
            sdk_path=sdk,
            api_key_env="HEBE_TEST_KEY",
            base_url=url,
            timeout_seconds=30,
            require_tool_call=True,
        )
    )
    executed = []
    tool = OptimizerTool(
        "read_evidence",
        "Read the authorized evidence",
        {"type": "object"},
        lambda args: executed.append(args) or {"acknowledged": True},
    )
    return session, tool, executed, requests, control


def test_required_tool_reminder_uses_same_real_session_and_actual_tool(required_tool_transport):
    session, tool, executed, requests, control = required_tool_transport
    control["mode"] = "text_then_tool"
    result = session.run("Complete the task", system_prompt="Test", skills=[], tools=[tool])
    assert len(requests) == 3 and len(executed) == 1
    assert result.usage["model_calls"] == 3 and result.usage["tool_calls"] == 1
    assert result.identity["require_tool_call"] is True
    assert [e for e in result.events if e["type"] == "required_tool_reminder"] == [
        {"type": "required_tool_reminder", "attempt": 1}
    ]
    assert len([e for e in result.events if e["type"] == "session_started"]) == 1
    # The second actual request keeps the first response and appends a user reminder.
    assert requests[1]["messages"][:-1] == [
        *requests[0]["messages"],
        {
            "role": "assistant",
            "content": "Controller evidence confirms the candidate was evaluated.",
        },
    ]
    assert "Ordinary assistant text does not complete" in json.dumps(
        requests[1]["messages"][-1]["content"]
    )
    assert len([e for e in result.events if e["type"] == "tool_result"]) == 1


@pytest.mark.parametrize("mode,expected_requests", [("text_only", 2), ("error", 1), ("length", 1)])
def test_required_tool_failure_stays_failure_without_unbounded_reminders(
    required_tool_transport, mode, expected_requests
):
    session, tool, executed, requests, control = required_tool_transport
    control["mode"] = mode
    events = []
    with pytest.raises(PiSessionError):
        session.run(
            "Complete the task",
            system_prompt="Test",
            skills=[],
            tools=[tool],
            on_event=events.append,
        )
    assert len(requests) == expected_requests and executed == []
    assert len([e for e in events if e["type"] == "required_tool_reminder"]) == int(
        mode == "text_only"
    )
    assert not any(e["type"] == "result" for e in events)


def test_required_tool_does_not_repeat_successful_or_failed_controller_calls(
    required_tool_transport,
):
    session, tool, executed, requests, _ = required_tool_transport
    result = session.run("Complete the task", system_prompt="Test", skills=[], tools=[tool])
    assert len(requests) == 2 and len(executed) == 1
    assert not any(e["type"] == "required_tool_reminder" for e in result.events)
    requests.clear()

    def fail(_args):
        raise RuntimeError("Rejected controller operation")

    events = []
    failed_tool = OptimizerTool(tool.name, tool.description, tool.parameters, fail)
    with pytest.raises(PiSessionError, match="RuntimeError"):
        session.run(
            "Complete the task",
            system_prompt="Test",
            skills=[],
            tools=[failed_tool],
            on_event=events.append,
        )
    assert len(requests) == 1
    assert not any(e["type"] == "required_tool_reminder" for e in events)


def test_required_tool_option_does_not_change_tool_free_planning(required_tool_transport):
    session, _, executed, requests, control = required_tool_transport
    control["mode"] = "text_only"
    result = session.run("Plan the task", system_prompt="Test", skills=[], tools=[])
    assert len(requests) == 1 and executed == []
    assert not any(e["type"] == "required_tool_reminder" for e in result.events)


def test_required_tool_schema_failure_does_not_start_a_reminder(required_tool_transport):
    session, tool, executed, requests, control = required_tool_transport
    control["arguments"] = {}
    strict_tool = OptimizerTool(
        tool.name,
        tool.description,
        {
            "type": "object",
            "properties": {"candidate": {"type": "string"}},
            "required": ["candidate"],
        },
        tool.handler,
    )
    events = []
    with pytest.raises(PiSessionError):
        session.run(
            "Complete the task",
            system_prompt="Test",
            skills=[],
            tools=[strict_tool],
            on_event=events.append,
        )
    assert len(requests) == 2 and executed == []
    assert not any(e["type"] == "required_tool_reminder" for e in events)
    assert any(
        e.get("event", {}).get("message", {}).get("role") == "toolResult"
        and e["event"]["message"].get("isError") is True
        for e in events
    )


def test_required_tool_is_opt_in_and_bound_to_session_identity(required_tool_transport):
    required, tool, executed, requests, control = required_tool_transport
    session = PiOptimizerSession(replace(required.config, require_tool_call=False))
    control["mode"] = "text_only"
    result = session.run("Complete the task", system_prompt="Test", skills=[], tools=[tool])
    assert len(requests) == 1 and executed == []
    assert session.identity["require_tool_call"] is False
    assert session.identity != required.identity
    assert not any(e["type"] == "required_tool_reminder" for e in result.events)


def test_required_tool_mode_refuses_durable_sessions_before_runtime(monkeypatch):
    session = PiOptimizerSession(
        PiOptimizerConfig(
            provider="fixture", model="fixture", api_key_env="UNUSED", require_tool_call=True
        )
    )
    monkeypatch.setattr(session, "_credential", lambda: pytest.fail("Must not read credentials"))
    with pytest.raises(ValueError, match="unavailable for durable"):
        session.run_durable(
            "Task", system_prompt="Test", skills=[], tools=[], on_checkpoint=lambda _: None
        )


def test_codex_required_tool_reminder_preserves_oauth_model_and_real_context(codex_transport):
    make_session, auth, requests, control = codex_transport
    control.write_text(json.dumps({"mode": "text_then_tool"}))
    original_auth = auth.read_bytes()
    executed = []
    tool = OptimizerTool(
        "read_evidence",
        "Read evidence",
        {"type": "object"},
        lambda args: executed.append(args) or {},
    )
    result = make_session(require_tool_call=True).run(
        "Complete", system_prompt="Test", skills=[], tools=[tool]
    )
    rows = [json.loads(line) for line in requests.read_text().splitlines()]
    assert len(rows) == 3 and len(executed) == 1
    assert all(row["oauth"] and row["body"]["model"] == "gpt-6-luna" for row in rows)
    assert len(rows[1]["body"]["input"]) > len(rows[0]["body"]["input"])
    assert result.usage["model_calls"] == 3 and result.usage["tool_calls"] == 1
    assert auth.read_bytes() == original_auth


def test_real_pi_runs_only_controller_tools_and_loads_exact_skills(
    real_pi, model_server, monkeypatch
):
    node, sdk = real_pi
    url, requests, _ = model_server
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret-never-log")
    events = []

    def evidence(arguments):
        assert events[-1]["type"] == "tool_call"  # journal before side effect
        assert arguments == {"candidate": "c0"}
        return {"score": 0.5, "execution_id": "synthetic-execution"}

    tool = OptimizerTool(
        "read_evidence",
        "Read a candidate's authorized evidence",
        {
            "type": "object",
            "properties": {"candidate": {"type": "string"}},
            "required": ["candidate"],
            "additionalProperties": False,
        },
        evidence,
    )
    session = PiOptimizerSession(
        PiOptimizerConfig(
            provider="synthetic-test",
            model="synthetic",
            node=node,
            sdk_path=sdk,
            api_key_env="HEBE_TEST_KEY",
            base_url=url,
            timeout_seconds=30,
        )
    )
    skills = [load_skill("optimize"), load_skill("diagnose")]
    result = session.run(
        "Inspect c0 evidence.",
        system_prompt="Only use controller tools.",
        skills=skills,
        tools=[tool],
        on_event=events.append,
    )
    assert "Controller evidence" in result.text
    assert len(requests) == 2
    assert result.usage["model_calls"] == 2
    assert result.usage["reported_cost"] is None
    assert result.identity["max_tokens"] == 16384
    assert requests[0].get("max_tokens", requests[0].get("max_completion_tokens")) == 16384
    assert all(
        [t["function"]["name"] for t in request["tools"]] == ["read_evidence"]
        for request in requests
    )
    rendered = json.dumps(requests[0]["messages"])
    for skill in skills:
        assert skill.sha256 in rendered
        assert skill.instructions in requests[0]["messages"][0]["content"]
    started = next(event for event in events if event["type"] == "session_started")
    assert started["tools"] == ["read_evidence"]
    assert started["sdk"] == "1.5.0"
    assert "synthetic-secret-never-log" not in json.dumps(events)


@pytest.mark.parametrize("api", ["openai-completions", "openai-responses"])
@pytest.mark.parametrize("temperature,top_p,seed", [(0, 1, 0), (0.7, 0.85, 1729)])
def test_real_pi_serializes_sampling_and_refuses_changed_seed_resume(
    real_pi, model_server, monkeypatch, api, temperature, top_p, seed
):
    node, sdk = real_pi
    url, requests, control = model_server
    control["mode"] = "text_only"
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    config = PiOptimizerConfig(
        provider="custom-sampling-fixture",
        model="sampling-fixture",
        node=node,
        sdk_path=sdk,
        api_key_env="HEBE_TEST_KEY",
        base_url=url,
        api=api,
        timeout_seconds=30,
        max_tokens=512,
        temperature=temperature,
        top_p=top_p,
        generation_seed=seed,
    )
    snapshots = []
    result = PiOptimizerSession(config).run_durable(
        "Reply briefly.",
        system_prompt="Only answer the public request.",
        skills=[],
        tools=[],
        on_checkpoint=snapshots.append,
    )
    assert result.text and len(requests) == 1
    request = requests[0]
    assert request["model"] == config.model
    assert request["temperature"] == result.identity["temperature"] == temperature
    assert request["top_p"] == result.identity["top_p"] == top_p
    assert request["seed"] == result.identity["generation_seed"] == seed
    assert request.get("max_output_tokens", request.get("max_completion_tokens")) == 512
    with pytest.raises(ValueError, match="checkpoint identity"):
        PiOptimizerSession(replace(config, generation_seed=seed + 1)).run_durable(
            "Reply briefly.",
            system_prompt="Only answer the public request.",
            skills=[],
            tools=[],
            checkpoint=snapshots[-1],
            on_checkpoint=lambda _: pytest.fail("Changed identity must not save a checkpoint"),
        )
    assert len(requests) == 1


def test_controller_error_aborts_real_session_not_a_success(real_pi, model_server, monkeypatch):
    node, sdk = real_pi
    url, requests, _ = model_server
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")

    def fail(_args):
        raise RuntimeError("unsafe detail synthetic-secret")

    session = PiOptimizerSession(
        PiOptimizerConfig(
            provider="synthetic-test",
            model="synthetic",
            node=node,
            sdk_path=sdk,
            api_key_env="HEBE_TEST_KEY",
            base_url=url,
            timeout_seconds=30,
        )
    )
    with pytest.raises(PiSessionError, match="RuntimeError") as error:
        session.run(
            "Read evidence",
            system_prompt="Test",
            skills=[],
            tools=[OptimizerTool("read_evidence", "Test", {"type": "object"}, fail)],
        )
    assert "synthetic-secret" not in str(error.value)
    assert len(requests) == 1


def test_provider_failure_is_not_retried_or_reported_as_success(real_pi, model_server, monkeypatch):
    node, sdk = real_pi
    url, requests, control = model_server
    control["mode"] = "error"
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    events = []
    session = PiOptimizerSession(
        PiOptimizerConfig(
            provider="synthetic-test",
            model="synthetic",
            node=node,
            sdk_path=sdk,
            api_key_env="HEBE_TEST_KEY",
            base_url=url,
            timeout_seconds=30,
        )
    )
    with pytest.raises(PiSessionError, match="model session failed"):
        session.run("Reply", system_prompt="Test", skills=[], tools=[], on_event=events.append)
    assert len(requests) == 1
    assert not any(event["type"] == "result" for event in events)
    assert "synthetic-secret" not in json.dumps(events)
    assert any(event["type"] == "error" for event in events)


def test_session_deadline_terminates_sdk_process(real_pi, model_server, monkeypatch):
    from alphahebe.integrations.pi import session as runtime

    node, sdk = real_pi
    url, _, control = model_server
    control["mode"] = "stall"
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    monkeypatch.setenv("UNRELATED_CREDENTIAL", "must-not-be-inherited")
    original_popen = runtime.subprocess.Popen
    processes = []

    def capture(*args, **kwargs):
        assert "UNRELATED_CREDENTIAL" not in kwargs["env"]
        if args[0] == [node, "--version"]:
            return original_popen(*args, **kwargs)
        assert kwargs["start_new_session"] is True
        process = original_popen(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(runtime.subprocess, "Popen", capture)
    session = PiOptimizerSession(
        PiOptimizerConfig(
            provider="synthetic-test",
            model="synthetic",
            node=node,
            sdk_path=sdk,
            api_key_env="HEBE_TEST_KEY",
            base_url=url,
            timeout_seconds=1,
        )
    )
    with pytest.raises(TimeoutError, match="deadline"):
        session.run("Reply", system_prompt="Test", skills=[], tools=[])
    assert len(processes) == 1
    assert processes[0].poll() is not None


def _durable_fixture_session(real_pi, url, **options):
    node, sdk = real_pi
    return PiOptimizerSession(
        PiOptimizerConfig(
            provider="synthetic-test",
            model="synthetic",
            node=node,
            sdk_path=sdk,
            api_key_env="HEBE_TEST_KEY",
            base_url=url,
            timeout_seconds=None,
            **options,
        )
    )


def test_expired_dispatch_reservation_never_reaches_the_provider(
    real_pi, model_server, monkeypatch
):
    from alphahebe.integrations.pi import session as runtime

    url, requests, _ = model_server
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    session = _durable_fixture_session(real_pi, url)
    deadline = time.monotonic() + 3
    expired_reservation = []
    acknowledgements = []
    popen = runtime.subprocess.Popen

    def track_ack(*args, **kwargs):
        process = popen(*args, **kwargs)
        if not str(args[0][-1]).endswith("bridge.mjs"):
            return process
        write = process.stdin.write

        def record_write(data):
            if json.loads(data).get("type") == "model_dispatch_ack":
                acknowledgements.append(True)
            return write(data)

        process.stdin.write = record_write
        return process

    monkeypatch.setattr(runtime.subprocess, "Popen", track_ack)

    def checkpoint(state):
        if state["provider_dispatches"] == 1 and not expired_reservation:
            time.sleep(max(0, deadline - time.monotonic()) + 0.05)
            expired_reservation.append(True)

    with pytest.raises(TimeoutError, match="deadline"):
        session.run_durable(
            "Reply",
            system_prompt="Test",
            skills=[],
            tools=[],
            on_checkpoint=checkpoint,
            deadline=deadline,
        )

    assert expired_reservation
    assert acknowledgements == []
    assert requests == []


@pytest.mark.parametrize("boundary", ["intent", "receipt", "message"])
def test_real_pi_resumes_interrupted_tool_round_without_repeating_completed_tool(
    boundary,
    real_pi,
    model_server,
    monkeypatch,
    tmp_path,
):
    url, requests, _ = model_server
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    session = _durable_fixture_session(real_pi, url)
    snapshots, executions = [], []
    tool = OptimizerTool(
        "read_evidence",
        "Read evidence",
        {"type": "object"},
        lambda args: executions.append(args) or {"score": 0.5},
    )

    def interrupt(snapshot):
        snapshot["controller_cursor"] = len(executions)
        snapshots.append(json.loads(json.dumps(snapshot)))
        messages, receipts = snapshot["messages"], snapshot["tool_receipts"]
        at_boundary = (
            boundary == "intent"
            and any(m["role"] == "assistant" for m in messages)
            or boundary == "receipt"
            and any("result" in r for r in receipts)
            or boundary == "message"
            and any(m["role"] == "toolResult" for m in messages)
        )
        if at_boundary:
            raise RuntimeError("Synthetic interruption")

    with pytest.raises(PiSessionError, match="RuntimeError"):
        session.run_durable(
            "Inspect evidence.",
            system_prompt="Only controller tools.",
            skills=[],
            tools=[tool],
            on_checkpoint=interrupt,
        )
    checkpoint_path = tmp_path / "pi-checkpoint.json"
    checkpoint_path.write_text(json.dumps(snapshots[-1], sort_keys=True), encoding="utf-8")
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    assert checkpoint["schema"] == "alphahebe.pi-session.v1"
    system_message = next(
        entry["message"]
        for entry in checkpoint["pi_entries"]
        if entry.get("message", {}).get("role") == "system"
    )
    assert list(system_message["sections"]) == ["cwd", "preamble"]
    if boundary != "message":
        assert len(requests) == 1
    else:
        assert len(requests) >= 1
    assert len(executions) == (0 if boundary == "intent" else 1)
    result = session.run_durable(
        "Inspect evidence.",
        system_prompt="Only controller tools.",
        skills=[],
        tools=[tool],
        checkpoint=checkpoint,
        on_checkpoint=lambda state: snapshots.append(state),
    )
    assert "Controller evidence" in result.text
    assert executions == [{"candidate": "c0"}]
    resumed_request = requests[-1]
    assert resumed_request["messages"][0] == requests[0]["messages"][0]
    assert sum(m["role"] == "user" for m in resumed_request["messages"]) == 1
    assert any(m.get("tool_call_id") == "call_test_1" for m in resumed_request["messages"])
    assert snapshots[-1]["phase"] == "completed"
    assert snapshots[-1]["controller_cursor"] == checkpoint["controller_cursor"]
    assert "synthetic-secret" not in json.dumps(snapshots)


def test_real_pi_completed_snapshot_returns_saved_answer_without_model_or_tool_call(
    real_pi,
    model_server,
    monkeypatch,
):
    url, requests, _ = model_server
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    session = _durable_fixture_session(real_pi, url)
    snapshots, executions = [], []
    tool = OptimizerTool(
        "read_evidence",
        "Evidence",
        {"type": "object"},
        lambda args: executions.append(args) or {"score": 1.0},
    )
    kwargs = dict(system_prompt="System", skills=[], tools=[tool], on_checkpoint=snapshots.append)
    first = session.run_durable("Inspect evidence.", **kwargs)
    # JSON.stringify emits 1 for the Python float 1.0. This must restore without
    # weakening the distinct true/1 corruption check below.
    assert type(snapshots[-1]["tool_receipts"][0]["result"]["score"]) is float
    wire = next(m for m in snapshots[-1]["messages"] if m["role"] == "toolResult")
    assert type(json.loads(wire["content"][0]["text"])["score"]) is int
    request_count = len(requests)
    monkeypatch.delenv("HEBE_TEST_KEY")
    monkeypatch.setattr(session, "_node_path", lambda: pytest.fail("No Node runtime needed"))
    monkeypatch.setattr(session, "_sdk_path", lambda: pytest.fail("No SDK launch needed"))
    second = session.run_durable("Inspect evidence.", checkpoint=snapshots[-1], **kwargs)
    assert second.text == first.text
    assert second.usage == first.usage
    assert len(requests) == request_count
    assert len(executions) == 1
    with pytest.raises(ValueError, match="checkpoint identity"):
        session.run_durable("Changed task.", checkpoint=snapshots[-1], **kwargs)
    assert len(requests) == request_count
    damaged = json.loads(json.dumps(snapshots[-1]))
    native_result = next(m for m in damaged["messages"] if m["role"] == "toolResult")
    native_result["content"][0]["text"] = json.dumps({"score": True})
    with pytest.raises(ValueError, match="feedback differs"):
        session.run_durable("Inspect evidence.", checkpoint=damaged, **kwargs)
    assert len(requests) == request_count
    damaged = json.loads(json.dumps(snapshots[-1]))
    damaged["binding"]["identity"]["isolate_process_group"] = 1
    with pytest.raises(ValueError, match="checkpoint identity"):
        session.run_durable("Inspect evidence.", checkpoint=damaged, **kwargs)
    assert len(requests) == request_count


def test_real_pi_request_failure_remains_counted_after_durable_resume(
    real_pi,
    model_server,
    monkeypatch,
):
    url, requests, control = model_server
    control["mode"] = "stall"
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    session = _durable_fixture_session(real_pi, url, request_timeout_seconds=0.2)
    snapshots, executions = [], []
    tool = OptimizerTool(
        "read_evidence",
        "Evidence",
        {"type": "object"},
        lambda args: executions.append(args) or {"score": 0.5},
    )
    kwargs = dict(system_prompt="System", skills=[], tools=[tool], on_checkpoint=snapshots.append)
    with pytest.raises(PiSessionInterrupted, match="model session failed"):
        session.run_durable("Inspect", **kwargs)
    assert len(requests) == 1
    failed = snapshots[-1]
    assert failed["messages"][-1]["stopReason"] == "error"
    control["mode"] = "success"
    result = session.run_durable("Inspect", checkpoint=failed, **kwargs)
    assert len(requests) == result.usage["model_calls"] == 3
    assert executions == [{"candidate": "c0"}]
    assert requests[0]["messages"][0] == requests[1]["messages"][0]
    assert [m["role"] for m in requests[1]["messages"]] == ["system", "user"]
    assert sum(m["role"] == "assistant" for m in snapshots[-1]["messages"]) == 3


def test_real_pi_request_timeout_fails_without_whole_session_deadline_or_retry(
    real_pi,
    model_server,
    monkeypatch,
):
    url, requests, control = model_server
    control["mode"] = "stall"
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    session = _durable_fixture_session(real_pi, url, request_timeout_seconds=0.2)
    events = []
    with pytest.raises(PiSessionInterrupted, match="model session failed"):
        session.run("Reply", system_prompt="System", skills=[], tools=[], on_event=events.append)
    assert len(requests) == 1
    assert not any(e["type"] == "result" for e in events)


@pytest.mark.parametrize(
    "mode,error_message,retryable",
    [
        ("error", "denied synthetic-secret", False),
        ("transient_error", "denied synthetic-secret", True),
        ("configuration_error", "This model allows at most 500 tokens; reduce max_tokens.", False),
        ("configuration_error", "Invalid request timeout parameter.", False),
        ("error", "Credential refused: timeout is not an authorization bypass.", False),
        ("transient_error", "Invalid request parameter reported by a temporary proxy.", True),
    ],
)
def test_real_pi_only_transient_provider_failure_allows_controller_retry(
    mode,
    error_message,
    retryable,
    real_pi,
    model_server,
    monkeypatch,
):
    url, requests, control = model_server
    control["mode"] = mode
    control["error_message"] = error_message
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    session = _durable_fixture_session(real_pi, url)
    with pytest.raises(PiSessionError) as failure:
        session.run_durable(
            "Reply", system_prompt="System", skills=[], tools=[], on_checkpoint=lambda _state: None
        )
    assert isinstance(failure.value, OptimizerSessionInterrupted) is retryable
    assert len(requests) == 1


def test_real_pi_sigkill_with_saved_receipt_is_retryable_and_does_not_repeat_tool(
    real_pi,
    model_server,
    monkeypatch,
):
    from alphahebe.integrations.pi import session as runtime

    url, requests, _ = model_server
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    session = _durable_fixture_session(real_pi, url)
    original_popen = runtime.subprocess.Popen
    processes, snapshots, executions = [], [], []

    def capture(argv, **kwargs):
        process = original_popen(argv, **kwargs)
        if len(argv) == 2 and argv[1].endswith("bridge.mjs"):
            processes.append(process)
        return process

    monkeypatch.setattr(runtime.subprocess, "Popen", capture)

    def kill_after_receipt(snapshot):
        snapshots.append(json.loads(json.dumps(snapshot)))
        if any("result" in receipt for receipt in snapshot["tool_receipts"]):
            os.killpg(processes[-1].pid, signal.SIGKILL)

    tool = OptimizerTool(
        "read_evidence",
        "Evidence",
        {"type": "object"},
        lambda args: executions.append(args) or {"score": 0.5},
    )
    kwargs = dict(system_prompt="System", skills=[], tools=[tool])
    with pytest.raises(PiSessionInterrupted):
        session.run_durable("Inspect", on_checkpoint=kill_after_receipt, **kwargs)
    assert processes[0].poll() is not None
    assert executions == [{"candidate": "c0"}]
    result = session.run_durable(
        "Inspect", checkpoint=snapshots[-1], on_checkpoint=snapshots.append, **kwargs
    )
    assert "Controller evidence" in result.text
    assert executions == [{"candidate": "c0"}]
    assert len(requests) == 2


def test_real_pi_long_controller_tool_is_not_bound_by_model_request_timeout(
    real_pi,
    model_server,
    monkeypatch,
):
    url, _, _ = model_server
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    session = _durable_fixture_session(real_pi, url, request_timeout_seconds=0.2)

    def slow_evidence(_args):
        time.sleep(0.4)
        return {"score": 0.5}

    result = session.run(
        "Inspect",
        system_prompt="System",
        skills=[],
        tools=[OptimizerTool("read_evidence", "Evidence", {"type": "object"}, slow_evidence)],
    )
    assert "Controller evidence" in result.text


def test_real_pi_sigkill_after_receipt_replays_multiple_tools_in_original_order(
    real_pi,
    model_server,
    monkeypatch,
):
    from alphahebe.integrations.pi import session as runtime

    url, requests, control = model_server
    control["mode"] = "two_tools"
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    session = _durable_fixture_session(real_pi, url)
    original_popen = runtime.subprocess.Popen
    processes, snapshots, executions = [], [], []

    def capture(argv, **kwargs):
        process = original_popen(argv, **kwargs)
        if len(argv) == 2 and argv[1].endswith("bridge.mjs"):
            processes.append(process)
        return process

    monkeypatch.setattr(runtime.subprocess, "Popen", capture)

    def kill_bridge(snapshot):
        snapshots.append(json.loads(json.dumps(snapshot)))
        if any("result" in receipt for receipt in snapshot["tool_receipts"]):
            os.killpg(processes[-1].pid, signal.SIGKILL)
            raise RuntimeError("Synthetic SIGKILL after stored result")

    tool = OptimizerTool(
        "read_evidence",
        "Evidence",
        {"type": "object"},
        lambda args: executions.append(args["candidate"]) or {"candidate": args["candidate"]},
    )
    with pytest.raises(PiSessionError, match="RuntimeError"):
        session.run_durable(
            "Inspect", system_prompt="System", skills=[], tools=[tool], on_checkpoint=kill_bridge
        )
    assert processes[0].poll() is not None
    assert executions == ["c0"]
    assert len(requests) == 1
    result = session.run_durable(
        "Inspect",
        system_prompt="System",
        skills=[],
        tools=[tool],
        checkpoint=snapshots[-1],
        on_checkpoint=snapshots.append,
    )
    assert "Controller evidence" in result.text
    assert executions == ["c0", "c1"]
    delivered = [m["tool_call_id"] for m in requests[-1]["messages"] if m["role"] == "tool"]
    assert delivered == ["call_test_1", "call_test_2"]


def test_real_pi_controller_reconciles_side_effect_when_receipt_save_fails(
    real_pi,
    model_server,
    monkeypatch,
):
    url, requests, _ = model_server
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    session = _durable_fixture_session(real_pi, url)
    snapshots, handler_calls, operation_receipts = [], [], {}

    def reconcile(args):
        handler_calls.append(args)
        # This represents the controller's separate durable operation store.
        key = args["candidate"]
        if key not in operation_receipts:
            operation_receipts[key] = {"score": 0.5, "execution_id": "already-evaluated"}
        return operation_receipts[key]

    tool = OptimizerTool("read_evidence", "Evidence", {"type": "object"}, reconcile)

    def refuse_result(snapshot):
        if any("result" in receipt for receipt in snapshot["tool_receipts"]):
            raise RuntimeError("Synthetic storage failure before result commit")
        snapshots.append(json.loads(json.dumps(snapshot)))

    with pytest.raises(PiSessionError, match="RuntimeError"):
        session.run_durable(
            "Inspect", system_prompt="System", skills=[], tools=[tool], on_checkpoint=refuse_result
        )
    assert len(operation_receipts) == 1
    assert "result" not in snapshots[-1]["tool_receipts"][0]
    session.run_durable(
        "Inspect",
        system_prompt="System",
        skills=[],
        tools=[tool],
        checkpoint=snapshots[-1],
        on_checkpoint=snapshots.append,
    )
    assert len(handler_calls) == 2
    assert len(operation_receipts) == 1
    assert len(requests) == 2


def test_real_pi_sigkill_after_final_result_does_not_repeat_model_turn(
    real_pi,
    model_server,
    monkeypatch,
):
    from alphahebe.integrations.pi import session as runtime

    url, requests, _ = model_server
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    session = _durable_fixture_session(real_pi, url)
    original_popen = runtime.subprocess.Popen
    processes, snapshots, executions = [], [], []

    def capture(argv, **kwargs):
        if len(argv) == 2 and argv[1].endswith("bridge.mjs"):
            if not processes:
                # Keep the real bridge alive only for this exact exit boundary.
                script = (
                    "setInterval(() => {}, 1000); await import("
                    + json.dumps(Path(argv[1]).as_uri())
                    + ");"
                )
                argv = [argv[0], "--input-type=module", "-e", script]
            process = original_popen(argv, **kwargs)
            processes.append(process)
            return process
        return original_popen(argv, **kwargs)

    monkeypatch.setattr(runtime.subprocess, "Popen", capture)

    def kill_final(event):
        if event["type"] == "result":
            os.killpg(processes[-1].pid, signal.SIGKILL)
            processes[-1].wait(timeout=5)

    tool = OptimizerTool(
        "read_evidence",
        "Evidence",
        {"type": "object"},
        lambda args: executions.append(args) or {"score": 0.5},
    )
    kwargs = dict(system_prompt="System", skills=[], tools=[tool], on_checkpoint=snapshots.append)
    with pytest.raises(PiSessionInterrupted, match="after producing"):
        session.run_durable("Inspect", on_event=kill_final, **kwargs)
    assert snapshots[-1]["phase"] == "running"
    assert snapshots[-1]["messages"][-1]["role"] == "assistant"
    assert len(requests) == 2
    result = session.run_durable("Inspect", checkpoint=snapshots[-1], **kwargs)
    assert "Controller evidence" in result.text
    assert snapshots[-1]["phase"] == "completed"
    assert executions == [{"candidate": "c0"}]
    assert len(requests) == result.usage["model_calls"] == 2


def test_real_pi_restores_sdk_coerced_arguments_and_refuses_mismatched_receipt(
    real_pi,
    model_server,
    monkeypatch,
):
    url, requests, control = model_server
    control["arguments"] = {"candidate": 3}
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    session = _durable_fixture_session(real_pi, url)
    snapshots, executions = [], []
    tool = OptimizerTool(
        "read_evidence",
        "Evidence",
        {
            "type": "object",
            "properties": {"candidate": {"type": "string"}},
            "required": ["candidate"],
        },
        lambda args: executions.append(args) or {"score": 0.5},
    )

    def interrupt(snapshot):
        snapshots.append(json.loads(json.dumps(snapshot)))
        if any("result" in receipt for receipt in snapshot["tool_receipts"]):
            raise RuntimeError("Synthetic interruption")

    with pytest.raises(PiSessionError):
        session.run_durable(
            "Inspect", system_prompt="System", skills=[], tools=[tool], on_checkpoint=interrupt
        )
    checkpoint = snapshots[-1]
    receipt = checkpoint["tool_receipts"][0]
    assert receipt["model_arguments"] == {"candidate": 3}
    assert receipt["arguments"] == {"candidate": "3"}
    damaged = json.loads(json.dumps(checkpoint))
    damaged["tool_receipts"][0]["model_arguments"] = {"candidate": 4}
    with pytest.raises(ValueError, match="receipt does not match"):
        session.run_durable(
            "Inspect",
            system_prompt="System",
            skills=[],
            tools=[tool],
            checkpoint=damaged,
            on_checkpoint=snapshots.append,
        )
    assert len(requests) == 1
    session.run_durable(
        "Inspect",
        system_prompt="System",
        skills=[],
        tools=[tool],
        checkpoint=checkpoint,
        on_checkpoint=snapshots.append,
    )
    assert executions == [{"candidate": "3"}]
    assert len(requests) == 2
    assert snapshots[-1]["session_id"] == checkpoint["session_id"]


def test_new_timeout_setting_preserves_existing_positional_config_arguments():
    config = PiOptimizerConfig(
        "custom",
        "fixture",
        "node",
        None,
        "HEBE_TEST_KEY",
        None,
        "http://localhost/v1",
        "openai-completions",
        "off",
        123,
        2048,
        512,
        False,
    )
    assert config.timeout_seconds == 123
    assert config.context_window == 2048
    assert config.max_tokens == 512
    assert config.isolate_process_group is False
    assert config.request_timeout_seconds == 300
    assert config.require_tool_call is False


def test_explicit_proxy_uses_real_sdk_connect_tunnel(real_pi, model_server, monkeypatch):
    url, requests, _ = model_server
    destination = urlsplit(url)
    connects = []

    class Proxy(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_CONNECT(self):
            # This fixture can only reach the local synthetic model, never the Internet.
            if self.path != destination.netloc:
                self.send_error(403)
                return
            connects.append(self.path)
            with socket.create_connection(
                (destination.hostname, destination.port), timeout=5
            ) as remote:
                self.send_response(200)
                self.end_headers()
                peers = [self.connection, remote]
                while True:
                    ready, _, _ = select.select(peers, [], [], 5)
                    if not ready:
                        return
                    for source in ready:
                        data = source.recv(65536)
                        if not data:
                            return
                        (remote if source is self.connection else self.connection).sendall(data)

    proxy = ThreadingHTTPServer(("127.0.0.1", 0), Proxy)
    thread = threading.Thread(target=proxy.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
        # Ambient proxy settings are not an authority for isolated Pi subprocesses.
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
        node, sdk = real_pi
        proxy_url = f"http://127.0.0.1:{proxy.server_port}"
        session = PiOptimizerSession(
            PiOptimizerConfig(
                provider="fixture",
                model="fixture",
                node=node,
                sdk_path=sdk,
                api_key_env="HEBE_TEST_KEY",
                base_url=url,
                http_proxy=proxy_url,
                timeout_seconds=30,
            )
        )
        result = session.run(
            "Inspect",
            system_prompt="Only controller tools.",
            skills=[],
            tools=[
                OptimizerTool(
                    "read_evidence", "Evidence", {"type": "object"}, lambda _: {"score": 0.5}
                )
            ],
        )
        assert "Controller evidence" in result.text
        assert len(requests) == 2
        assert connects and set(connects) == {destination.netloc}
        assert result.identity["http_proxy"] == proxy_url
    finally:
        proxy.shutdown()
        proxy.server_close()
        thread.join()


@pytest.mark.parametrize("flag", [None, 0, 1, "true"])
def test_strict_arguments_requires_an_explicit_boolean(flag):
    with pytest.raises(ValueError, match="strict_arguments must be a boolean"):
        OptimizerTool("inspect", "Inspect", {"type": "object"}, lambda _: {}, flag)


def _typed_plan_tool(executions, *, strict_arguments=True):
    # Exercise the actual offered plan schema through the real pinned bridge.
    from alphahebe.integrations.improver.local import _SUBMIT

    return OptimizerTool(
        "read_evidence",
        "Submit a bounded plan fixture",
        _SUBMIT,
        lambda args: executions.append(args) or {"acknowledged": True},
        strict_arguments=strict_arguments,
    )


def _typed_plan_arguments():
    return {
        "plan": {
            "parent_version_id": "observed-version",
            "action": "improve_harness",
            "rationale": "A synthetic transport contract, not a model decision.",
            "evidence_refs": ["observed-version"],
            "method": "numeric-configuration",
            "configuration": {"seed": 0, "timeout_seconds": 60},
            "budget": {
                "improver_calls": 1,
                "wall_seconds": 60,
                "optimizer_calls": 1,
                "training_steps": None,
            },
            "validation": {"measurement": "objective", "criteria": {}},
            "data_refs": [{"ref": "observed-ref", "kind": "fixture", "detail": None}],
        }
    }


@pytest.mark.parametrize("legacy", [False, True])
def test_strict_plan_arguments_reach_pinned_sdk_unchanged(required_tool_transport, legacy):
    session, _, executions, requests, control = required_tool_transport
    arguments = _typed_plan_arguments()
    if legacy:
        arguments = {"plan_json": json.dumps(arguments["plan"])}
    control["arguments"] = arguments
    tool = _typed_plan_tool(executions)
    session.run("Inspect", system_prompt="System", skills=[], tools=[tool])
    assert executions == [arguments]
    assert len(requests) == 2
    assert requests[0]["tools"][0]["function"]["parameters"] == tool.parameters


@pytest.mark.parametrize("value", [True, "1", None])
def test_strict_plan_refuses_sdk_budget_coercion_before_handler(required_tool_transport, value):
    session, _, executions, requests, control = required_tool_transport
    arguments = _typed_plan_arguments()
    arguments["plan"]["budget"]["improver_calls"] = value
    control["arguments"] = arguments
    events = []
    with pytest.raises(PiSessionError, match="inspect the recorded error event"):
        session.run(
            "Inspect",
            system_prompt="System",
            skills=[],
            tools=[_typed_plan_tool(executions)],
            on_event=events.append,
        )
    assert executions == [] and len(requests) == 2
    assert not any(event["type"] == "tool_call" for event in events)
    assert any(
        "Raw arguments" in json.dumps(event.get("event", {}).get("message", {})) for event in events
    )
    # Strictness is opt-in; the historical SDK conversion remains unchanged.
    requests.clear()
    session.run(
        "Inspect",
        system_prompt="System",
        skills=[],
        tools=[_typed_plan_tool(executions, strict_arguments=False)],
    )
    assert len(executions) == 1 and len(requests) == 2
    assert executions[0]["plan"]["budget"]["improver_calls"] == (0 if value is None else 1)
    assert type(executions[0]["plan"]["budget"]["improver_calls"]) is int


@pytest.mark.parametrize("case", ["valid", "legacy", "boolean", "string", "null"])
def test_strict_plan_restored_call_checks_original_arguments(
    real_pi,
    model_server,
    monkeypatch,
    case,
):
    url, requests, control = model_server
    monkeypatch.setenv("HEBE_TEST_KEY", "synthetic-secret")
    session = PiOptimizerSession(
        replace(_durable_fixture_session(real_pi, url).config, timeout_seconds=30)
    )
    arguments = _typed_plan_arguments()
    if case == "legacy":
        arguments = {"plan_json": json.dumps(arguments["plan"])}
    elif case not in {"valid", "legacy"}:
        arguments["plan"]["budget"]["improver_calls"] = {
            "boolean": True,
            "string": "1",
            "null": None,
        }[case]
    control["arguments"] = arguments
    snapshots, executions = [], []
    tool = _typed_plan_tool(executions)

    def interrupt(snapshot):
        snapshots.append(json.loads(json.dumps(snapshot)))
        if any(message["role"] == "assistant" for message in snapshot["messages"]):
            raise RuntimeError("Synthetic interruption before tool dispatch")

    options = dict(system_prompt="System", skills=[], tools=[tool])
    with pytest.raises(PiSessionError, match="RuntimeError"):
        session.run_durable("Inspect", on_checkpoint=interrupt, **options)
    checkpoint = snapshots[-1]
    assert executions == [] and len(requests) == 1
    assert checkpoint["binding"]["tools"][0]["strict_arguments"] is True
    assert checkpoint["messages"][-1]["content"][0]["arguments"] == arguments
    # A changed argument policy cannot reuse the same saved session.
    with pytest.raises(ValueError, match="checkpoint identity"):
        session.run_durable(
            "Inspect",
            system_prompt="System",
            skills=[],
            tools=[replace(tool, strict_arguments=False)],
            checkpoint=checkpoint,
            on_checkpoint=snapshots.append,
        )
    if case in {"valid", "legacy"}:
        session.run_durable(
            "Inspect",
            checkpoint=checkpoint,
            on_checkpoint=snapshots.append,
            **options,
        )
        assert executions == [arguments] and len(requests) == 2
    else:
        events = []
        with pytest.raises(PiSessionError, match="inspect the recorded error event"):
            session.run_durable(
                "Inspect",
                checkpoint=checkpoint,
                on_checkpoint=snapshots.append,
                on_event=events.append,
                **options,
            )
        assert executions == [] and len(requests) == 1
        assert not any(event["type"] == "tool_call" for event in events)
        assert any(
            event["type"] == "error"
            and event["message"] == "Raw arguments for read_evidence do not match its schema"
            for event in events
        )
