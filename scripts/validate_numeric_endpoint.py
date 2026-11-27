"""Bounded Linux numeric acceptance against an admitted original FP8 endpoint.

The selected Pi or bounded-chat runtime/model supplies optimizer edits and adaptive
choices. Constructed endpoint tests qualify transport guards only, never real
numeric execution.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import http.server
import importlib
import importlib.abc
import importlib.metadata
import importlib.util
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import zipfile
from dataclasses import asdict, replace
from pathlib import Path


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def read_bound(path, expected):
    if not re.fullmatch(r"[a-f0-9]{64}", expected) or digest(path) != expected:
        raise ValueError(f"Receipt hash mismatch: {path}")
    return json.loads(Path(path).read_text())


def endpoint_port(api_base):
    if not isinstance(api_base, str):
        raise ValueError("Runtime endpoint must be an explicit loopback HTTP /v1 URL")
    match = re.fullmatch(r"http://127\.0\.0\.1:([0-9]+)/v1", api_base)
    if match is None or not 1 <= int(match[1]) <= 65535:
        raise ValueError("Runtime endpoint must be an explicit loopback HTTP /v1 URL")
    return int(match[1])


def validate_admission(receipt, runtime_profile, *, inference_version="0.19.1"):
    fields = {"api_base", "model", "execution_path", "tensor_parallel_size", "gpu_uuids"}
    if not isinstance(runtime_profile, dict) or set(runtime_profile) != fields:
        raise ValueError("Runtime profile must bind endpoint, model, execution path, TP and GPUs")
    endpoint_port(runtime_profile["api_base"])
    for key in ("model", "execution_path"):
        value = runtime_profile[key]
        if not isinstance(value, str) or not value.strip() or any(ord(c) < 32 for c in value):
            raise ValueError(f"Runtime profile requires a nonempty {key}")
    tp, uuids = runtime_profile["tensor_parallel_size"], runtime_profile["gpu_uuids"]
    if type(tp) is not int or tp < 1 or not isinstance(uuids, list) or len(uuids) != tp:
        raise ValueError("Runtime profile TP must match its explicit GPU UUID list")
    if any(
        not isinstance(value, str)
        or not re.fullmatch(r"GPU-[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}", value)
        for value in uuids
    ) or len(set(uuids)) != len(uuids):
        raise ValueError("Runtime profile requires unique NVIDIA GPU UUIDs")
    required = {
        "schema": "alpha.original-fp8-runtime.v1",
        "status": "passed",
        "service_live": True,
        "non_thinking": True,
        "revision": "017b9c7af6b5689d5dd426a76e0bc077eb5ca20a",
        "context_window": 8192,
        "weight_quantization": "fp8",
        "activation_dtype": "bfloat16",
        **runtime_profile,
    }
    for key, value in required.items():
        if type(receipt.get(key)) is not type(value) or receipt.get(key) != value:
            raise ValueError(f"Unadmitted model runtime field: {key}")
    for key in ("snapshot_inventory_sha256", "inference_lock_sha256"):
        if not re.fullmatch(r"[a-f0-9]{64}", receipt.get(key, "")):
            raise ValueError(f"Missing admitted hash: {key}")
    if not receipt.get("runtime_versions") or not receipt.get("probes"):
        raise ValueError("Actual runtime versions and protocol probes are required")
    if not isinstance(inference_version, str) or not re.fullmatch(
        r"[0-9]+\.[0-9]+\.[0-9]+", inference_version
    ):
        raise ValueError("An explicit inference version is required")
    if receipt["runtime_versions"].get("distributions", {}).get("vllm") != inference_version:
        raise ValueError("The admitted inference stack differs from its explicit version")
    return receipt


def check_live_runtime(receipt):
    pid, expected = receipt.get("server_pid"), receipt.get("server_start_ticks")
    if type(pid) is not int or pid <= 0 or type(expected) is not int or expected <= 0:
        raise ValueError("Live receipt must bind server_pid and server_start_ticks")
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    if fields[0] == "Z" or int(fields[19]) != expected:
        raise ValueError("Admitted service is no longer the same live process")


def validate_request(request, alias, *, transport="pi"):
    if transport not in {"pi", "bounded-chat"}:
        raise ValueError("Unknown numeric transport")
    if not isinstance(request, dict) or request.get("model") != alias:
        raise ValueError("Request model differs from the admitted alias")
    fields = [key for key in ("max_tokens", "max_completion_tokens") if key in request]
    if len(fields) != 1 or any(key in request for key in ("max_output_tokens", "max_new_tokens")):
        raise ValueError("Exactly one recognized output budget is required")
    value = request[fields[0]]
    if type(value) is not int or not 0 < value <= 1024:
        raise ValueError("Output budget must be an integer between 1 and 1024")
    if transport == "pi":
        if request.get("stream") is not True:
            raise ValueError("Pi acceptance requires a streaming response")
    elif (
        request.get("stream", False) is not False
        or request.get("return_token_ids") is not True
        or request.get("logprobs") is not True
        or type(request.get("top_logprobs")) is not int
        or request["top_logprobs"] != 0
        or type(request.get("top_k")) is not int
        or request["top_k"] != -1
    ):
        raise ValueError("Bounded chat requires non-streaming native token/logprob evidence")
    if request.get("temperature") != 0 or request.get("top_p") != 1 or request.get("seed") != 0:
        raise ValueError("Frozen sampling requires temperature=0, top_p=1, seed=0")
    if "n" in request and (type(request["n"]) is not int or request["n"] != 1):
        raise ValueError("Multiple completions are not admitted")
    if request.get("chat_template_kwargs", {"enable_thinking": False}) != {
        "enable_thinking": False
    }:
        raise ValueError("Thinking is not admitted")
    return request


def build_gate(
    report,
    output,
    alias,
    max_calls,
    save,
    port,
    *,
    request_seconds=90,
    deadline=None,
    transport="pi",
):
    """Bound and retain actual requests without owning the external model server."""

    active = set()
    lock = threading.Lock()
    cancelled = threading.Event()

    def disconnect(sock):
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        finally:
            sock.close()

    class Gate(http.server.BaseHTTPRequestHandler):
        @classmethod
        def cancel(cls):
            # Shutdown only sockets admitted by this proxy. New accepted sockets
            # fail closed even if they arrive between cancellation and shutdown.
            with lock:
                cancelled.set()
                sockets = tuple(active)
            for sock in sockets:
                disconnect(sock)

        def register(self, sock):
            with lock:
                if cancelled.is_set() or self.expired.is_set():
                    disconnect(sock)
                    raise TimeoutError("owned proxy request was cancelled")
                active.add(sock)
                self.owned_sockets.add(sock)

        def setup(self):
            super().setup()
            self.expired = threading.Event()
            self.owned_sockets = set()
            self.register(self.connection)
            remaining = request_seconds
            if deadline is not None:
                remaining = min(remaining, deadline - time.monotonic())
            self.absolute_deadline = time.monotonic() + max(0, remaining)
            self.connection.settimeout(max(0.001, remaining))
            self.timer = threading.Timer(max(0, remaining), self.expire)
            self.timer.start()

        def expire(self):
            with lock:
                self.expired.set()
                report.setdefault("gate_errors", []).append("absolute request deadline exceeded")
                sockets = tuple(self.owned_sockets)
            for sock in sockets:
                disconnect(sock)

        def handle(self):
            try:
                super().handle()
            except (OSError, ValueError):
                # The caller observes transport failure; the ledger must retain it
                # even if its generation adapter handles that failure internally.
                report.setdefault("gate_errors", []).append("owned proxy transport interrupted")

        def finish(self):
            self.timer.cancel()
            self.timer.join(1)
            try:
                super().finish()
            finally:
                with lock:
                    for sock in self.owned_sockets:
                        active.discard(sock)

        def log_message(self, *values):
            pass

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                report.setdefault("gate_errors", []).append("invalid request length")
                self.send_error(400)
                return
            if self.path != "/v1/chat/completions" or not 0 < length <= 1024 * 1024:
                report.setdefault("gate_errors", []).append("invalid request path or size")
                self.send_error(400)
                return
            body = self.rfile.read(length)
            try:
                request = json.loads(body)
                validate_request(request, alias, transport=transport)
            except (AssertionError, ValueError, TypeError, AttributeError):
                report.setdefault("gate_errors", []).append("invalid model request")
                self.send_error(400, "request violates the frozen profile")
                return
            request["chat_template_kwargs"] = {"enable_thinking": False}
            body = json.dumps(request).encode()
            if len(report["requests"]) >= max_calls:
                report.setdefault("gate_errors", []).append("frozen request limit exceeded")
                self.send_error(429, "frozen request limit")
                return
            index = len(report["requests"])
            report["requests"].append({"body": request})
            save()
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=request_seconds)
            upstream = None
            try:
                remaining = self.absolute_deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("owned proxy deadline expired before connect")
                upstream = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.register(upstream)
                upstream.settimeout(remaining)
                upstream.connect(("127.0.0.1", port))
                connection.sock = upstream
                connection.request("POST", self.path, body, {"Content-Type": "application/json"})
                response = connection.getresponse()
                if transport == "bounded-chat":
                    if response.status != 200 or not response.getheader(
                        "Content-Type", ""
                    ).startswith("application/json"):
                        raise ValueError("Native endpoint must return HTTP 200 application/json")
                    raw = response.read(4 * 1024 * 1024 + 1)
                    if len(raw) > 4 * 1024 * 1024 or not isinstance(json.loads(raw), dict):
                        raise ValueError("Native response exceeds four MiB or is not an object")
                    evidence = output / f"response-{index}.json"
                    evidence.write_bytes(raw)
                    report["requests"][index].update(
                        response_sha256=digest(evidence),
                        response_bytes=len(raw),
                        response_status=response.status,
                    )
                    save()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                if response.status != 200 or not response.getheader("Content-Type", "").startswith(
                    "text/event-stream"
                ):
                    raise ValueError("streaming endpoint must return HTTP 200 event-stream")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                total = 0
                tail = b""
                with (output / f"response-{index}.sse").open("wb") as evidence:
                    while True:
                        chunk = response.read1(16384)
                        if not chunk:
                            break
                        total += len(chunk)
                        tail = (tail + chunk)[-128:]
                        if total > 4 * 1024 * 1024:
                            raise ValueError("stream exceeds four MiB")
                        evidence.write(chunk)
                        evidence.flush()
                        self.wfile.write(chunk)
                        self.wfile.flush()
                if not tail.rstrip().endswith(b"data: [DONE]"):
                    raise ValueError("Provider stream lacks its terminal DONE frame")
                report["requests"][index].update(
                    response_sha256=digest(output / f"response-{index}.sse"),
                    response_bytes=total,
                    response_status=response.status,
                )
                save()
            finally:
                if upstream is not None:
                    with lock:
                        active.discard(upstream)
                        self.owned_sockets.discard(upstream)
                    upstream.close()
                connection.close()

    return Gate


def run_fixed(repository, adapter, parent, jobs, store, optimizer, output, report, save):
    from alphahebe.optimization.control.improvement.contracts import (
        ImprovementBudget,
        ImprovementPlan,
        ValidationPlan,
    )
    from alphahebe.workflows.numeric.objective import fixed_recipe

    run_id = "fixed"
    plan = ImprovementPlan(
        parent.version_id,
        "improve_harness",
        "Execute the declared fixed numeric optimization and measure the published artifact.",
        evidence_refs=(parent.artifact_ref,),
        method="numeric-configuration",
        configuration={"seed": 0, "timeout_seconds": 600},
        budget=ImprovementBudget(
            improver_calls=1,
            optimizer_calls=1,
            target_measurements=9,
            wall_seconds=600,
            training_steps=0,
        ),
        validation=ValidationPlan("objective", {"direction": "minimize", "comparison": "strict"}),
    )
    job_id = "fixed-numeric"
    config_identity = fixed_recipe(
        optimizer, output=output / "admission-only", run_id=run_id
    ).identity
    search = config_identity["configuration"]["search"]
    assert (
        search["iterations"] == 1 and search["max_trials"] == 6 and search["max_tool_calls"] == 64
    )
    report["product_search_limits"] = search
    submitted = store.submit(plan, job_id, run_id)
    report["submitted"] = asdict(submitted)
    save()
    deadline = time.monotonic() + 615
    while True:
        job = jobs.status(job_id)
        if job.state in {"succeeded", "failed", "cancelled"}:
            break
        if time.monotonic() >= deadline:
            raise TimeoutError("Original numeric job exceeded its outer observation bound")
        time.sleep(0.1)
    report["job"] = asdict(job)
    assert job.cleanup_confirmed, "No owned execution-group cleanup confirmation"
    assert job.state == "succeeded", job.error
    result = store.status(job_id)
    receipt = jobs.result(job_id)
    report["result"] = asdict(result)
    report["receipt"] = receipt
    selected = repository.get_version(result.effective_version_id)
    loaded = adapter.read_config(selected)
    report["loaded_configuration"] = loaded
    publication = receipt["publication"]
    assert publication["parent"]["result"]["score"] == 14
    # Independent golden oracle reads the committed configuration; no new target execution.
    expected = 10 + (loaded["config"]["x"] - 2) ** 2
    assert publication["selected"]["result"]["score"] == expected
    assert selected.version_id == publication["selected"]["version_id"]
    before_requests = len(report["requests"]["optimizer"])
    assert 1 <= before_requests <= 48 and not report.get("gate_errors")
    assert store.submit(plan, job_id, run_id) == result
    assert store.status(job_id) == result
    assert len(report["requests"]["optimizer"]) == before_requests
    assert len(repository.list_jobs(run_id)) == 1
    report["duplicate_and_readback_additional_generation_requests"] = 0
    report["measured_outcome"] = result.outcome
    report["quality_improvement"] = expected < 14
    assert result.outcome == ("improved" if expected < 14 else "no_improvement")
    assert jobs.reconcile(job_id) == job
    unsupported = replace(plan, configuration={**dict(plan.configuration), "resume": True})
    try:
        store.submit(unsupported, "unsupported-continuation", run_id)
    except ValueError:
        pass
    else:
        raise AssertionError("Unsupported optimizer continuation was accepted")
    assert len(repository.list_jobs(run_id)) == 1
    assert len(report["requests"]["optimizer"]) == before_requests
    report["unsupported_continuation_rejected_without_effects"] = True


def run_adaptive(repository, adapter, parent, optimizer, decision, output, report):
    from alphahebe.optimization.control.improvement.contracts import ImprovementBudget
    from alphahebe.optimization.control.improvement.tools import (
        campaign_journal_path,
        parse_journal,
    )
    from alphahebe.workflows.numeric.adaptive import NumericImprovementJobs
    from alphahebe.workflows.numeric.campaign import read_numeric_campaign, run_numeric_campaign
    from alphahebe.workflows.numeric.jobs import NumericJobs
    from alphahebe.workflows.numeric.objective import fixed_recipe

    run_id = "adaptive"
    campaign_output = output / "campaign"
    budget = ImprovementBudget(
        improver_calls=2,
        optimizer_calls=1,
        target_measurements=10,
        wall_seconds=600,
        training_steps=0,
    )

    search = fixed_recipe(optimizer, output=output / "admission-only", run_id=run_id).identity[
        "configuration"
    ]["search"]
    assert (
        search["iterations"] == 1 and search["max_trials"] == 6 and search["max_tool_calls"] == 64
    )
    report["product_search_limits"] = search
    report["campaign_budget"] = asdict(budget)
    arguments = dict(
        optimizer=optimizer,
        decision=decision,
        output=campaign_output,
        budget=budget,
    )

    result = json.loads(
        json.dumps(run_numeric_campaign(repository, run_id, parent.version_id, **arguments))
    )

    report["campaign"] = result
    assert not result["state"]["errors"] and result["state"]["turns"] == 1
    assert result["initial_measurements"] == result["decision_session_limit"] == 1
    assert len(result["jobs"]) == 1, (
        "A no-job decision is retained but does not meet adaptive-job acceptance"
    )
    jobs = NumericJobs(repository, campaign_output / "jobs")
    job_id = result["jobs"][0]["job_id"]
    job = jobs.status(job_id)
    report["job"] = asdict(job)
    assert job.cleanup_confirmed and job.state == "succeeded", job.error
    receipt = jobs.result(job_id)
    report["receipt"] = receipt
    store = NumericImprovementJobs(jobs, optimizer)
    measured = store.status(job_id)
    report["measured_job"] = asdict(measured)
    selected = repository.get_version(measured.effective_version_id)
    loaded = adapter.read_config(selected)
    report["loaded_configuration"] = loaded
    expected = 10 + (loaded["config"]["x"] - 2) ** 2
    assert receipt["publication"]["parent"]["result"]["score"] == 14
    assert receipt["publication"]["selected"]["result"]["score"] == expected
    assert selected.version_id == receipt["publication"]["selected"]["version_id"]
    incumbent = selected if expected < 14 else parent
    incumbent_score = expected if expected < 14 else 14
    assert result["observation"]["target_version_id"] == incumbent.version_id
    assert result["observation"]["measured"] == {"objective": incumbent_score}
    assert measured.usage.target_measurements == 9 and measured.usage.optimizer_calls == 1
    assert measured.usage.training_steps == 0
    assert measured.outcome == ("improved" if expected < 14 else "no_improvement")
    report["measured_outcome"] = measured.outcome
    report["quality_improvement"] = expected < 14
    entries = parse_journal(campaign_journal_path(campaign_output / "tools", run_id))
    accepted = [e for e in entries if e.kind == "submission_accepted"]
    statuses = [
        e
        for e in entries
        if e.kind == "status_served"
        and e.payload["job_id"] == job_id
        and e.payload["status"] == "succeeded"
    ]
    decisions = [e for e in entries if e.kind == "decision"]
    assert len(accepted) == 1 and statuses and decisions
    assert accepted[0].sequence < statuses[-1].sequence < decisions[-1].sequence
    assert decisions[-1].payload["action"] in {"retain", "stop"}
    assert decisions[-1].payload["rationale"].strip()
    journal = read_numeric_campaign(campaign_output)
    assert journal["terminal"] == result
    decision_journal = json.loads((campaign_output / "decision.json").read_text())
    from alphahebe._internal.json_file import digest as object_digest

    assert object_digest(decision_journal["state"]) == decision_journal["digest"]
    assert decision_journal["state"]["identity"]["max_tool_calls"] == 32
    assert decision_journal["state"]["identity"]["timeout_seconds"] == 600
    terminal = decision_journal["state"]["terminal"]
    names = [c["name"] for c in terminal["tool_calls"]]
    assert len(names) <= 32 and "capabilities" in names and "submit" in names and "status" in names
    assert (
        names.index("capabilities")
        < names.index("submit")
        < max(i for i, n in enumerate(names) if n == "status")
    )
    # The actual next model request must contain the returned terminal job result.
    returned = []
    for row in report["requests"]["decision"]:
        for message in row["body"].get("messages", []):
            if message.get("role") != "tool":
                continue
            content = message.get("content")
            texts = (
                [content]
                if isinstance(content, str)
                else [x.get("text", "") for x in content or [] if isinstance(x, dict)]
            )
            for text in texts:
                try:
                    value = json.loads(text)
                except (ValueError, TypeError):
                    continue
                if (
                    isinstance(value, dict)
                    and value.get("job_id") == job_id
                    and value.get("status") == "succeeded"
                ):
                    returned.append(value)
    assert returned, "No terminal job observation reached a subsequent real decision-model request"
    assert any(value.get("effective_version_id") == selected.version_id for value in returned)
    report["decision_terminal"] = terminal
    report["returned_measurements_seen_by_model"] = returned
    assert not report.get("gate_errors")
    counts = {name: len(rows) for name, rows in report["requests"].items()}
    assert 1 <= counts["decision"] <= 12 and 1 <= counts["optimizer"] <= 48
    assert len(repository.list_jobs(run_id)) == 1
    saved = (campaign_output / "campaign.json").read_bytes()
    assert read_numeric_campaign(campaign_output) == journal
    assert jobs.result(job_id) == receipt and store.status(job_id) == measured
    try:
        run_numeric_campaign(repository, run_id, parent.version_id, **arguments)
    except FileExistsError:
        pass
    else:
        raise AssertionError("Existing campaign was silently executed again")
    assert (campaign_output / "campaign.json").read_bytes() == saved
    assert {name: len(rows) for name, rows in report["requests"].items()} == counts
    assert len(repository.list_jobs(run_id)) == 1
    report["read_and_reuse_additional_generation_requests"] = 0
    report["generation_counts"] = counts
    assert jobs.reconcile(job_id) == job


def installed_probe(manifest, wheelhouse, *, transport="pi"):
    """Bind complete imported package bytes to the approved wheelhouse."""
    for name in (
        "alphadiana",
        "alphaapollo",
        "torch",
        *(["transformers"] if transport == "pi" else []),
        "alphacore_cli",
        "alphacore_gui",
    ):
        if importlib.util.find_spec(name) is not None:
            raise ValueError(f"Standalone environment unexpectedly contains {name}")
    from alphacore.identity import measure_package

    identities = {}
    for name in ("alphacore", "alphahebe"):
        selected = manifest["packages"][name]
        wheel = wheelhouse / selected["wheel_filename"]
        if wheel.name != selected["wheel_filename"] or digest(wheel) != selected["sha256"]:
            raise ValueError(f"Unapproved wheel for {name}")
        module = importlib.import_module(name)
        measured = measure_package(module, name)
        if measured["install_kind"] != "wheel" or not measured["record_verified"]:
            raise ValueError(f"{name} must be a verified non-editable wheel")
        if not Path(module.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
            raise ValueError(f"{name} imports outside its environment")
        if importlib.metadata.version(name) != selected["version"]:
            raise ValueError(f"Unexpected installed version for {name}")
        with zipfile.ZipFile(wheel) as archive:
            expected = {
                path[len(name) + 1 :]: hashlib.sha256(archive.read(path)).hexdigest()
                for path in archive.namelist()
                if path.startswith(name + "/") and not path.endswith("/")
            }
        if measured["files"] != expected:
            raise ValueError(f"Installed {name} differs from its approved wheel")
        identities[name] = {"selected": selected, "measured": measured}
    return identities


def sdk_inventory(root):
    root = root.resolve()
    inventory = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink() and not path.resolve().is_relative_to(root):
            raise ValueError(f"SDK symlink escapes frozen runtime root: {path}")
        if path.is_file():
            inventory[str(path.relative_to(root))] = digest(path)
    return inventory


def validate_pi_runtime(inputs):
    if inputs.get("schema") != "alphahebe.pi-linux-runtime.v1":
        raise ValueError("A frozen Linux Pi runtime receipt is required")
    node, sdk, root = (Path(inputs[key]).resolve() for key in ("node", "sdk", "sdk_root"))
    if not sdk.is_relative_to(root) or digest(node) != inputs["node_sha256"]:
        raise ValueError("Pi/Node runtime identity differs from admission")
    observed = subprocess.run(
        [str(node), "--version"],
        check=True,
        timeout=10,
        capture_output=True,
        text=True,
        env={"PATH": os.defpath},
    ).stdout.strip()
    if observed != inputs.get("node_version") or observed != "v24.22.2":
        raise ValueError("This Linux profile requires the admitted Node v24.22.2")
    package = json.loads((sdk / "package.json").read_text())
    if (package.get("name"), package.get("version")) != (
        "@earendil-works/pi-coding-agent",
        "1.5.0",
    ):
        raise ValueError("This profile requires Pi SDK 1.5.0")
    if sdk_inventory(root) != inputs["sdk_files"] or not inputs["sdk_files"]:
        raise ValueError("Pi runtime file inventory changed")
    return node, sdk


def validate_chat_runtime(inputs, identity=None):
    """Bind tokenizer, transport implementation and dependency bytes to this profile."""
    required = {"backend", "tokenizer_files", "distributions", "implementation_sha256"}
    if (
        not isinstance(inputs, dict)
        or set(inputs) != {"schema", "inference_version", "tokenizer_path", "session_identity"}
        or inputs["schema"] != "alphahebe.bounded-chat-linux-runtime.v1"
        or not isinstance(inputs["inference_version"], str)
        or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", inputs["inference_version"])
        or not isinstance(inputs["session_identity"], dict)
        or set(inputs["session_identity"]) != required
        or inputs["session_identity"]["backend"] != "bounded-chat.v1"
        or not inputs["session_identity"]["tokenizer_files"]
        or not inputs["session_identity"]["distributions"]
        or not Path(inputs["tokenizer_path"]).is_absolute()
    ):
        raise ValueError("A frozen bounded-chat tokenizer/runtime receipt is required")
    if identity is not None:
        if any(identity.get(key) != value for key, value in inputs["session_identity"].items()):
            raise ValueError("Bounded-chat implementation/tokenizer/dependencies changed")
        if identity["config"]["tokenizer_path"] != inputs["tokenizer_path"]:
            raise ValueError("Bounded-chat tokenizer path changed")
    return inputs


def check_session_identity(identity, expected):
    required = {
        "package",
        "version",
        "bridge_sha256",
        "auth_bridge_sha256",
        "model_runtime_sha256",
        "codex_stream_sha256",
        "runtime_lock_sha256",
    }
    if set(expected) != required or any(
        identity.get(key) != value for key, value in expected.items()
    ):
        raise ValueError("Pi bridge/package identity differs from the frozen runtime")


def check_publication(report):
    """Independent numeric oracle over the actually reloaded published artifact."""
    loaded, receipt = report["loaded_configuration"], report["receipt"]
    x = loaded["config"]["x"]
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError("Published x is not finite numeric data")
    expected = 10 + (x - 2) ** 2
    if receipt["publication"]["parent"]["result"]["score"] != 14:
        raise ValueError("Parent objective differs from the independent oracle")
    if receipt["publication"]["selected"]["result"]["score"] != expected:
        raise ValueError("Published objective differs from the independent oracle")
    if receipt["usage"]["target_measurements"] != 9 or receipt["usage"]["optimizer_calls"] != 1:
        raise ValueError("Numeric execution exceeded or omitted its measured recipe")
    if receipt["usage"]["training_steps"] != 0:
        raise ValueError("Training is outside this profile")
    return {"x": x, "score": expected, "improved": expected < 14}


def reject_changed_identity(repository, run_id):
    from alphahebe.runs.provenance import implementation_identity
    from alphahebe.runs.repository import IntegrityError

    records = repository.list_jobs(run_id)
    assert len(records) == 1
    job = records[0]
    assert dict(job.implementation) == implementation_identity()
    before = asdict(job)
    altered = {**dict(job.implementation), "code_digest": "unapproved-implementation"}
    try:
        repository.record_job_dispatch(job.job_id, job.dispatch_id, implementation=altered)
    except IntegrityError:
        pass
    else:
        raise AssertionError("Changed implementation was permitted to dispatch")
    assert asdict(repository.get_job(job.job_id)) == before


def discovery_worker(output, api_base):
    connection = http.client.HTTPConnection("127.0.0.1", endpoint_port(api_base), timeout=10)
    try:
        connection.request("GET", "/v1/models")
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError("Discovery requires HTTP 200 without redirects")
        data = response.read(1024 * 1024 + 1)
        if len(data) > 1024 * 1024:
            raise ValueError("Discovery exceeded one MiB")
        json.loads(data)
        output.write_bytes(data)
    finally:
        connection.close()


class ForbidProviders(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"alphaapollo", "alphadiana"}:
            raise ImportError("Standalone numeric acceptance forbids " + fullname)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("fixed", "adaptive"))
    parser.add_argument("--transport", choices=("pi", "bounded-chat"), default="pi")
    parser.add_argument("--optimizer-request-cap", type=int, default=48)
    for name in (
        "admission",
        "runtime-profile",
        "runtime-inputs",
        "manifest",
        "wheelhouse",
        "output",
    ):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in (
        "admission-sha256",
        "runtime-profile-sha256",
        "runtime-inputs-sha256",
        "manifest-sha256",
        "recipe-sha256",
        "recipe-revision",
    ):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    if not 1 <= args.optimizer_request_cap <= 48:
        raise ValueError("optimizer-request-cap must retain a remaining budget between 1 and 48")
    if sys.platform != "linux" or not sys.flags.isolated or sys.flags.optimize:
        raise ValueError("Run on Linux with python -I and assertions enabled")
    if digest(__file__) != args.recipe_sha256 or not re.fullmatch(
        r"[a-f0-9]{40}", args.recipe_revision
    ):
        raise ValueError("Recipe bytes/revision are not the declared frozen source")
    args.output.mkdir(parents=True, exist_ok=False)
    output = args.output.resolve()
    deadline_seconds = 660 if args.profile == "fixed" else 900
    report = {
        "schema": "alphahebe.numeric-linux-fp8.v1",
        "status": "running",
        "profile": args.profile,
        "transport": args.transport,
        "recipe_sha256": digest(__file__),
        "declared_recipe_revision": args.recipe_revision,
        "argv": sys.argv,
        "python": sys.version,
        "started_unix": time.time(),
        "limits": {
            "optimizer_requests": args.optimizer_request_cap,
            "decision_requests": 12 if args.profile == "adaptive" else 0,
            "optimizer_tools": 64,
            "decision_tools": 32,
            "output_tokens": 1024,
            "request_seconds": 90,
            "job_seconds": 600,
            "outer_seconds": deadline_seconds,
            "cleanup_seconds": 60,
            "training_steps": 0,
        },
        "requests": {"optimizer": [], "decision": []},
        "gate_errors": [],
    }
    lock = threading.RLock()
    gates, repository, admission, runtime_inputs, before = [], None, None, None, None
    blocker = ForbidProviders()
    failure = None

    def save():
        with lock:
            (output / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")

    def expired(signum, frame):
        raise TimeoutError("Numeric profile exceeded its outer execution watchdog")

    previous_alarm = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, deadline_seconds)
    absolute_deadline = time.monotonic() + deadline_seconds
    save()
    try:
        runtime_profile = read_bound(args.runtime_profile, args.runtime_profile_sha256)
        runtime_inputs = read_bound(args.runtime_inputs, args.runtime_inputs_sha256)
        if args.transport == "bounded-chat":
            validate_chat_runtime(runtime_inputs)
        admission = validate_admission(
            read_bound(args.admission, args.admission_sha256),
            runtime_profile,
            inference_version=(
                runtime_inputs["inference_version"]
                if args.transport == "bounded-chat"
                else "0.19.1"
            ),
        )
        port = endpoint_port(admission["api_base"])
        check_live_runtime(admission)
        manifest = read_bound(args.manifest, args.manifest_sha256)
        if args.transport == "pi":
            node, sdk = validate_pi_runtime(runtime_inputs)
        before = installed_probe(manifest, args.wheelhouse, transport=args.transport)
        report.update(
            admission_sha256=args.admission_sha256,
            runtime_profile_sha256=args.runtime_profile_sha256,
            runtime_profile=runtime_profile,
            manifest_sha256=args.manifest_sha256,
            runtime_inputs_sha256=args.runtime_inputs_sha256,
            installed_before=before,
        )
        sys.meta_path.insert(0, blocker)
        with (output / "discovery.log").open("wb") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    __file__,
                    "_discovery",
                    str(output / "models.json"),
                    admission["api_base"],
                ],
                timeout=10,
                check=True,
                stdout=log,
                stderr=log,
            )
        models = json.loads((output / "models.json").read_text())
        if admission["model"] not in {row["id"] for row in models["data"]}:
            raise ValueError("Admitted model alias is absent from the live endpoint")
        from alphahebe.integrations.pi import PiOptimizerConfig, PiOptimizerSession
        from alphahebe.runs import RunRepository
        from alphahebe.workflows.numeric.adaptive import NumericImprovementJobs
        from alphahebe.workflows.numeric.jobs import NumericJobs
        from alphahebe.workflows.numeric.objective import configuration_adapter

        urls = {}
        for role in ("optimizer", "decision") if args.profile == "adaptive" else ("optimizer",):
            directory = output / role
            directory.mkdir()
            state = {"requests": report["requests"][role], "gate_errors": report["gate_errors"]}
            handler = build_gate(
                state,
                directory,
                admission["model"],
                args.optimizer_request_cap if role == "optimizer" else 12,
                save,
                port,
                deadline=absolute_deadline,
                transport=args.transport,
            )
            server = http.server.HTTPServer(("127.0.0.1", 0), handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            gates.append((handler, server, thread))
            thread.start()
            urls[role] = f"http://127.0.0.1:{server.server_port}/v1"
        if args.transport == "bounded-chat":
            from alphahebe.integrations.providers.bounded_chat import (
                ChatOptimizerConfig,
                ChatOptimizerSession,
            )

            optimizer = ChatOptimizerConfig(
                model=admission["model"],
                base_url=urls["optimizer"],
                tokenizer_path=Path(runtime_inputs["tokenizer_path"]),
                context_window=8192,
                max_tokens=1024,
                min_output_tokens=512,
                max_requests=args.optimizer_request_cap,
                max_tool_calls=64,
                timeout_seconds=600,
                request_timeout_seconds=90,
            )

            def session_identity(config, role):
                session = ChatOptimizerSession(
                    config,
                    state_path=output / (role + "-preflight-budget.json"),
                    scope=role + "-preflight",
                )
                identity = session.preflight()
                validate_chat_runtime(runtime_inputs, identity)
                return identity
        else:
            os.environ["HEBE_LOCAL_ACCEPTANCE_KEY"] = "local-acceptance-no-remote-credential"
            optimizer = PiOptimizerConfig(
                provider="hebe-linux-fp8",
                model=admission["model"],
                node=str(node),
                sdk_path=sdk,
                api_key_env="HEBE_LOCAL_ACCEPTANCE_KEY",
                base_url=urls["optimizer"],
                api="openai-completions",
                thinking_level="off",
                timeout_seconds=600,
                request_timeout_seconds=90,
                context_window=8192,
                max_tokens=1024,
                isolate_process_group=False,
                temperature=0,
                top_p=1,
                generation_seed=0,
            )

            def session_identity(config, role):
                identity = PiOptimizerSession(config).preflight()
                check_session_identity(identity, runtime_inputs["session_identity"])
                return identity

        report["session_identity"] = session_identity(optimizer, "optimizer")
        repository = RunRepository(output / "history")
        repository.create_run(
            args.profile, {"purpose": "one actual Linux original-FP8 numeric profile"}
        )
        adapter = configuration_adapter(repository, args.profile)
        parent = adapter.seed({"name": "numeric-demo", "version": "1", "config": {"x": 0}})
        if args.profile == "fixed":
            jobs = NumericJobs(repository, output / "jobs")
            store = NumericImprovementJobs(jobs, optimizer)
            run_fixed(repository, adapter, parent, jobs, store, optimizer, output, report, save)
        else:
            decision = replace(
                optimizer,
                base_url=urls["decision"],
                **(
                    {"max_requests": 12, "max_tool_calls": 32}
                    if args.transport == "bounded-chat"
                    else {"isolate_process_group": True}
                ),
            )
            report["decision_session_identity"] = session_identity(decision, "decision")
            run_adaptive(repository, adapter, parent, optimizer, decision, output, report)
        report["independent_publication_oracle"] = check_publication(report)
        reject_changed_identity(repository, args.profile)
        report["changed_implementation_rejected_without_effects"] = True
        if report["gate_errors"]:
            raise ValueError("Transport refusal/failure invalidates this attempt")
        report["status"] = "passed"
    except BaseException as error:
        failure = error
        report.update(status="failed", error=repr(error))
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_alarm)
        cleanup_deadline = time.monotonic() + 60
        for handler, server, thread in gates:
            handler.cancel()
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
            if thread.is_alive():
                report.update(status="failed", proxy_cleanup_error="Proxy thread remains alive")
        if repository is not None:
            try:
                root = output / ("campaign/jobs" if args.profile == "adaptive" else "jobs")
                jobs = NumericJobs(repository, root)
                records = repository.list_jobs(args.profile)
                for row in records:
                    if jobs.status(row.job_id).state not in {"succeeded", "failed", "cancelled"}:
                        jobs.cancel(row.job_id)
                final = []
                for row in records:
                    while True:
                        job = jobs.status(row.job_id)
                        if (
                            job.state in {"succeeded", "failed", "cancelled"}
                            or time.monotonic() >= cleanup_deadline
                        ):
                            break
                        time.sleep(0.1)
                    final.append(asdict(job))
                    if not job.cleanup_confirmed:
                        raise RuntimeError("Owned numeric job cleanup is unconfirmed")
                report["final_jobs"] = final
            except BaseException as error:
                report.update(status="failed", job_cleanup_error=repr(error))
        if blocker in sys.meta_path:
            sys.meta_path.remove(blocker)
        try:
            if before is not None:
                report["installed_after"] = installed_probe(
                    manifest, args.wheelhouse, transport=args.transport
                )
                assert report["installed_after"] == before
                assert digest(args.manifest) == args.manifest_sha256
            if runtime_inputs is not None:
                if args.transport == "pi":
                    validate_pi_runtime(runtime_inputs)
                else:
                    validate_chat_runtime(
                        runtime_inputs, session_identity(optimizer, "optimizer-after")
                    )
                assert digest(args.runtime_inputs) == args.runtime_inputs_sha256
            if admission is not None:
                check_live_runtime(admission)
                assert digest(args.admission) == args.admission_sha256
            assert digest(__file__) == args.recipe_sha256
            if digest(args.runtime_profile) != args.runtime_profile_sha256:
                raise ValueError("Admitted runtime profile changed during execution")
            report["input_identity_unchanged"] = True
        except BaseException as error:
            report.update(status="failed", identity_error=repr(error))
        report["model_service_cleanup"] = (
            "External admitted service remains owned by its launcher; no stop was attempted."
        )
        if report["gate_errors"] or time.monotonic() > cleanup_deadline:
            report.update(status="failed", cleanup_or_transport_budget_failed=True)
        report["finished_unix"] = time.time()
        save()
    print(json.dumps({"status": report["status"], "report": str(output / "report.json")}))
    if failure is not None:
        raise failure
    if report["status"] != "passed":
        raise RuntimeError("Numeric acceptance cleanup/identity did not pass")


if __name__ == "__main__":
    if sys.argv[1:2] == ["_discovery"]:
        discovery_worker(Path(sys.argv[2]), sys.argv[3])
    else:
        main()
