"""Actual fixed pipelines and process ownership behind durable job reservations."""

import json
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import psutil
import pytest

from alphahebe.integrations.pi import PiOptimizerConfig
from alphahebe.optimization.lifecycle.contracts.improvement import (
    ImprovementBudget,
    ImprovementPlan,
    ValidationPlan,
)
from alphahebe.runs import RunRepository, UnknownRecordError
from alphahebe.workflows.numeric import jobs as jobs_module
from alphahebe.workflows.numeric.adaptive import NumericImprovementJobs
from alphahebe.workflows.numeric.jobs import NumericJobs
from alphahebe.workflows.numeric.objective import configuration_adapter


def wait_for(predicate, *, timeout=15):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = predicate()
        if result:
            return result
        time.sleep(0.02)
    raise AssertionError("bounded process condition did not complete")


def alive(pid):
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def dead(info):
    return all(not alive(pid) for pid in [info["pipeline"], info["guardian"], *info["descendants"]])


@pytest.fixture
def scenario(tmp_path):
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    source = fixture / "session.py"
    source.write_bytes((Path(__file__).parents[3] / "fixtures/numeric_session.py").read_bytes())
    (fixture / "options.json").write_text('{"mode":"complete"}')
    repository = RunRepository(tmp_path / "history")
    repository.create_run("campaign", {"purpose": "numeric job lifecycle fixture"})
    jobs = NumericJobs(repository, tmp_path / "jobs")
    optimizer = PiOptimizerConfig(
        provider="local-fixture",
        model="numeric-fixture",
        base_url="http://127.0.0.1:1/v1",
        api_key_env="ALPHAHEBE_TEST_LOCAL_KEY",
        isolate_process_group=False,
        timeout_seconds=10,
    )
    arguments = dict(
        job_id="numeric-one",
        run_id="campaign",
        request_digest="a" * 64,
        plan_digest="b" * 64,
        optimizer=optimizer,
        timeout_seconds=10,
        _session_factory=str(source) + ":create",
    )
    yield jobs, fixture, arguments
    # Every process test has bounded owned cleanup even if its assertions fail.
    if (fixture / "started.json").exists():
        info = json.loads((fixture / "started.json").read_text())
        for pid in [*info["descendants"], info["pipeline"], info["guardian"], info["supervisor"]]:
            try:
                process = psutil.Process(pid)
                if process.status() != psutil.STATUS_ZOMBIE:
                    process.kill()
                process.wait(5)
            except psutil.NoSuchProcess:
                pass


def started(fixture):
    path = fixture / "started.json"
    return wait_for(lambda: json.loads(path.read_text()) if path.exists() else None)


def terminal(jobs, job_id):
    def read():
        job = jobs.status(job_id)
        return job if job.state in {"succeeded", "failed", "cancelled", "uncertain"} else None

    return wait_for(read)


def test_actual_pipeline_receipts_reopen_and_duplicate_never_dispatch(scenario, monkeypatch):
    jobs, fixture, arguments = scenario
    jobs.submit(**arguments)
    info = started(fixture)
    job = terminal(jobs, arguments["job_id"])
    assert job.state == "succeeded", (
        job,
        (jobs._directory(job.job_id) / "supervisor.log").read_text(),
    )
    assert job.cleanup_confirmed
    assert wait_for(lambda: dead(info))
    receipt = jobs.result(job.job_id)
    assert receipt["result"]["search_score"] == 10
    assert receipt["result"]["trials_used"] == 6
    assert receipt["result"]["acceptance"]["status"] == "passed"
    assert any(name.startswith("private/executions/receipts/") for name in receipt["files"])
    assert (fixture / "calls").read_text() == "optimizer\n"
    reopened = NumericJobs(RunRepository(jobs.repository.root), jobs.root)
    monkeypatch.setattr(
        jobs_module,
        "subprocess",
        SimpleNamespace(Popen=lambda *a, **kw: pytest.fail("duplicate dispatch")),
    )
    assert reopened.submit(**arguments) == job
    assert reopened.result(job.job_id) == receipt
    assert reopened.cancel(job.job_id) == job
    foreign = NumericJobs(jobs.repository, jobs.root.with_name("other-jobs"))
    with pytest.raises(ValueError, match="job belongs to another execution root"):
        foreign.result(job.job_id)
    output = jobs._directory(job.job_id) / "execution/result.json"
    output.write_text("{}")
    with pytest.raises(ValueError, match="receipt bytes changed"):
        reopened.result(job.job_id)


@pytest.mark.parametrize("operation", ["cancel", "timeout"])
def test_real_blocked_pipeline_and_descendant_are_stopped(scenario, operation):
    jobs, fixture, arguments = scenario
    job_id = arguments["job_id"]
    (fixture / "options.json").write_text('{"mode":"block"}')
    if operation == "timeout":
        arguments["timeout_seconds"] = 2
    jobs.submit(**arguments)
    info = started(fixture)
    assert all(alive(pid) for pid in [info["pipeline"], *info["descendants"]])
    if operation == "cancel":
        foreign = NumericJobs(jobs.repository, jobs.root.with_name("other-jobs"))
        with pytest.raises(ValueError, match="job belongs to another execution root"):
            foreign.cancel(job_id)
        assert not jobs.status(job_id).cancel_requested
        assert alive(info["pipeline"])
        assert jobs.cancel(job_id).cancel_requested
    job = terminal(jobs, job_id)
    assert job.state == ("cancelled" if operation == "cancel" else "failed"), job
    assert job.cleanup_confirmed
    assert wait_for(lambda: dead(info))
    with pytest.raises(RuntimeError, match="no completed"):
        jobs.result(job.job_id)


def test_lost_supervisor_kills_owned_group_and_never_restarts(scenario, monkeypatch):
    jobs, fixture, arguments = scenario
    (fixture / "options.json").write_text('{"mode":"block"}')
    jobs.submit(**arguments)
    info = started(fixture)
    os.kill(info["supervisor"], signal.SIGKILL)
    assert wait_for(lambda: dead(info))
    reopened = NumericJobs(RunRepository(jobs.repository.root), jobs.root)
    job = reopened.reconcile(arguments["job_id"])
    assert job.state == "uncertain" and not job.cleanup_confirmed
    monkeypatch.setattr(
        jobs_module,
        "subprocess",
        SimpleNamespace(Popen=lambda *a, **kw: pytest.fail("crash redispatch")),
    )
    assert reopened.submit(**arguments).dispatch_id == job.dispatch_id
    assert (fixture / "calls").read_text() == "optimizer\n"


def test_failed_pipeline_retains_log_without_success_receipt(scenario):
    jobs, fixture, arguments = scenario
    (fixture / "options.json").write_text('{"mode":"fail"}')
    jobs.submit(**arguments)
    info = started(fixture)
    job = terminal(jobs, arguments["job_id"])
    assert job.state == "failed" and job.cleanup_confirmed
    assert wait_for(lambda: dead(info))
    assert "scripted optimizer failed" in (jobs._directory(job.job_id) / "pipeline.log").read_text()


def test_concurrent_submit_launches_one_actual_optimizer(scenario):
    jobs, fixture, arguments = scenario
    barrier = Barrier(4)

    def submit():
        barrier.wait(5)
        return jobs.submit(**arguments)

    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(lambda _: submit(), range(4)))
    assert len({job.dispatch_id for job in records if job.dispatch_id}) == 1
    started(fixture)
    assert terminal(jobs, arguments["job_id"]).state == "succeeded"
    assert (fixture / "calls").read_text() == "optimizer\n"


@pytest.mark.parametrize("phase", ["before_receipt", "after_receipt"])
def test_receipt_write_failure_or_postcommit_crash_never_repeats_execution(
    scenario, monkeypatch, phase
):
    jobs, fixture, arguments = scenario
    original_popen = subprocess.Popen
    code = """
import os, sys
from alphahebe.runs import RunRepository, UnknownRecordError
from alphahebe.workflows.numeric._internal import job_worker
phase = sys.argv.pop(1)
original = RunRepository.finish_job
def finish(self, *args, **kwargs):
    if phase == 'before_receipt':
        raise OSError('actual supervisor receipt write fault')
    original(self, *args, **kwargs)
    os._exit(19)
RunRepository.finish_job = finish
job_worker.main()
"""

    def faulty_supervisor(command, **kwargs):
        assert command[4:6] == ["alphahebe.workflows.numeric._internal.job_worker", "supervise"]
        return original_popen(
            [sys.executable, "-I", "-B", "-c", code, phase, *command[5:]], **kwargs
        )

    monkeypatch.setattr(
        jobs_module,
        "subprocess",
        SimpleNamespace(Popen=faulty_supervisor, DEVNULL=subprocess.DEVNULL),
    )
    jobs.submit(**arguments)
    info = started(fixture)
    job = terminal(jobs, arguments["job_id"])
    assert wait_for(lambda: dead(info))
    assert wait_for(lambda: not alive(info["supervisor"]))
    if phase == "before_receipt":
        assert job.state == "uncertain" and not job.cleanup_confirmed
        with pytest.raises(RuntimeError, match="no completed"):
            jobs.result(job.job_id)
        assert (jobs._directory(job.job_id) / "execution/result.json").exists()
        assert (
            "actual supervisor receipt write fault"
            in (jobs._directory(job.job_id) / "supervisor.log").read_text()
        )
    else:
        assert job.state == "succeeded" and job.cleanup_confirmed
        assert jobs.result(job.job_id)["result"]["search_score"] == 10
    monkeypatch.setattr(
        jobs_module,
        "subprocess",
        SimpleNamespace(Popen=lambda *a, **kw: pytest.fail("receipt recovery redispatch")),
    )
    assert jobs.submit(**arguments).dispatch_id == job.dispatch_id
    assert (fixture / "calls").read_text() == "optimizer\n"


def test_submitting_process_can_exit_without_abandoning_owned_job(scenario):
    jobs, fixture, arguments = scenario
    serialized = dict(arguments, optimizer=asdict(arguments["optimizer"]))
    code = """
import json, os, sys
from alphahebe.integrations.pi import PiOptimizerConfig
from alphahebe.runs import RunRepository, UnknownRecordError
from alphahebe.workflows.numeric.jobs import NumericJobs
arguments = json.loads(sys.argv[3])
arguments['optimizer'] = PiOptimizerConfig(**arguments['optimizer'])
NumericJobs(RunRepository(sys.argv[1]), sys.argv[2]).submit(**arguments)
os._exit(0)
"""
    child = subprocess.Popen(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            code,
            str(jobs.repository.root),
            str(jobs.root),
            json.dumps(serialized),
        ]
    )
    try:
        assert child.wait(10) == 0
        info = started(fixture)
        job = terminal(jobs, arguments["job_id"])
        assert job.state == "succeeded" and job.cleanup_confirmed
        assert wait_for(lambda: dead(info))
        assert jobs.result(job.job_id)["result"]["search_score"] == 10
        assert (fixture / "calls").read_text() == "optimizer\n"
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(5)


def test_reserved_but_unacknowledged_launch_cannot_be_retried(scenario, monkeypatch):
    jobs, fixture, arguments = scenario

    def refused(*args, **kwargs):
        raise OSError("launch refused")

    monkeypatch.setattr(
        jobs_module, "subprocess", SimpleNamespace(Popen=refused, DEVNULL=subprocess.DEVNULL)
    )
    with pytest.raises(OSError, match="launch refused"):
        jobs.submit(**arguments)
    job = jobs.status(arguments["job_id"])
    assert job.state == "uncertain" and not job.cleanup_confirmed
    monkeypatch.setattr(
        jobs_module,
        "subprocess",
        SimpleNamespace(Popen=lambda *a, **kw: pytest.fail("launch retried")),
    )
    assert jobs.submit(**arguments) == job
    assert not (fixture / "calls").exists()


@pytest.mark.parametrize(
    "changes",
    [
        {"base_url": "https://example.com/v1"},
        {"base_url": None},
        {"isolate_process_group": True},
        {"timeout_seconds": None},
        {
            "codex_auth_file": Path("credentials.json"),
            "api_key_env": None,
            "provider": "openai-codex",
            "base_url": None,
        },
        {"http_proxy": "http://localhost:10"},
    ],
)
def test_unadmitted_endpoint_or_lifecycle_refuses_before_reservation(scenario, changes):
    jobs, fixture, arguments = scenario
    arguments["optimizer"] = replace(arguments["optimizer"], **changes)
    with pytest.raises(ValueError):
        jobs.submit(**arguments)
    assert jobs.repository.list_jobs("campaign") == ()
    assert not (fixture / "calls").exists()


def test_recipe_uses_only_canonical_provider_neutral_factories(tmp_path):
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            """
import importlib.abc
import json
import sys
from pathlib import Path

class ForbidProviders(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'alphadiana', 'alphaapollo'}:
            raise AssertionError('optional provider imported: ' + fullname)

sys.meta_path.insert(0, ForbidProviders())
sys.path.insert(0, sys.argv[1])
from alphahebe.integrations.pi import PiOptimizerConfig
from alphahebe.workflows.numeric.objective import fixed_recipe

optimizer = PiOptimizerConfig(
    provider='local-fixture', model='numeric-fixture',
    base_url='http://127.0.0.1:1/v1', api_key_env='ALPHAHEBE_TEST_LOCAL_KEY',
    isolate_process_group=False, timeout_seconds=10,
)
config = fixed_recipe(optimizer, output=Path(sys.argv[2]), run_id='numeric')
encoded = json.dumps(config.identity)
assert 'alphahebe.workflows.numeric.objective:' in encoded
assert 'alphadiana' not in encoded and 'alphaapollo' not in encoded
assert not any(name.split('.')[0] in {'alphadiana', 'alphaapollo'} for name in sys.modules)
""",
            str(Path(jobs_module.__file__).resolve().parents[2]),
            str(tmp_path / "output"),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )


def improvement(scenario):
    jobs, fixture, arguments = scenario
    adapter = configuration_adapter(jobs.repository, "campaign")
    parent = adapter.seed({"name": "numeric-demo", "version": "1", "config": {"x": 0}})
    store = NumericImprovementJobs(
        jobs, arguments["optimizer"], _session_factory=arguments["_session_factory"]
    )
    plan = ImprovementPlan(
        parent.version_id,
        "improve_harness",
        "Measure and improve the public numeric objective",
        evidence_refs=(parent.artifact_ref,),
        method="numeric-configuration",
        configuration={"seed": 0, "timeout_seconds": 10},
        budget=ImprovementBudget(
            improver_calls=1,
            optimizer_calls=1,
            target_measurements=9,
            wall_seconds=10,
            training_steps=0,
        ),
        validation=ValidationPlan("objective", {"direction": "minimize", "comparison": "strict"}),
    )
    return store, plan, parent


def test_real_improvement_projection_loads_canonical_version_and_accounts_all_measurements(
    scenario, monkeypatch
):
    jobs, fixture, arguments = scenario
    store, plan, parent = improvement(scenario)
    store.submit(plan, arguments["job_id"], "campaign")
    info = started(fixture)
    assert terminal(jobs, arguments["job_id"]).state == "succeeded"
    assert wait_for(lambda: dead(info))
    result = store.status(arguments["job_id"])
    assert result.status == "succeeded" and result.outcome == "improved" and result.validated
    assert result.usage.target_measurements == 9
    assert result.usage.optimizer_calls == result.usage.improver_calls == 1
    assert result.usage.training_steps == 0 and result.usage.wall_seconds > 0
    version = jobs.repository.get_version(result.effective_version_id)
    assert version.parent_version_ids == (parent.version_id,)
    loaded = configuration_adapter(jobs.repository, "campaign").read_config(version)
    assert loaded["config"]["x"] == 2
    publication = json.loads(Path(result.measurement_refs[0]).read_text())
    rows = publication["state"]["terminal"]
    assert rows["selected"]["version_id"] == version.version_id
    assert rows["parent"]["result"]["score"] == 14
    assert rows["selected"]["result"]["score"] == 10
    monkeypatch.setattr(
        jobs_module,
        "subprocess",
        SimpleNamespace(Popen=lambda *a, **kw: pytest.fail("campaign receipt redispatch")),
    )
    assert store.submit(plan, arguments["job_id"], "campaign") == result
    assert store.status(arguments["job_id"]) == result
    assert (fixture / "calls").read_text() == "optimizer\n"
    Path(result.measurement_refs[0]).unlink()
    with pytest.raises(FileNotFoundError):
        store.status(arguments["job_id"])


@pytest.mark.parametrize("defect", ["retry", "boolean_retry", "empty_sessions", "extra_segment"])
def test_receipt_rejects_retries_or_unconfigured_rollover_without_new_execution(
    scenario, monkeypatch, defect
):
    from alphahebe.workflows.fixed.config import parse_pipeline_config
    from alphahebe.workflows.numeric._internal import job_worker

    jobs, fixture, arguments = scenario
    store, plan, _ = improvement(scenario)
    store.submit(plan, arguments["job_id"], "campaign")
    info = started(fixture)
    job = terminal(jobs, arguments["job_id"])
    assert job.state == "succeeded" and wait_for(lambda: dead(info))
    stored = json.loads(json.dumps(asdict(job)["inputs"]))["configuration"]
    config = parse_pipeline_config(stored["configuration"], base_dir=stored["base_dir"])
    assert config.search["controller_session_rollover"] is False
    output = jobs._directory(job.job_id) / "execution"
    path = output / "private/search-result.json"
    original = path.read_bytes()
    changed = json.loads(original)
    if defect == "retry":
        changed["session_restarts"]["count"] = 1
    elif defect == "boolean_retry":
        changed["session_restarts"]["count"] = False
    elif defect == "empty_sessions":
        changed["sessions"] = []
    else:
        changed["sessions"].append(changed["sessions"][0])
    read = job_worker.read_bytes

    def altered(root, name, **kwargs):
        return (
            json.dumps(changed).encode()
            if name == "private/search-result.json"
            else read(root, name, **kwargs)
        )

    monkeypatch.setattr(job_worker, "read_bytes", altered)
    with pytest.raises(ValueError, match="exceeded the admitted profile"):
        job_worker._receipt(output, config, 1, job)
    assert path.read_bytes() == original
    assert (fixture / "calls").read_text() == "optimizer\n"


@pytest.mark.parametrize("defect", ["budget", "criteria", "evidence", "method", "parent"])
def test_numeric_campaign_refuses_uncovered_or_unbound_plan_before_dispatch(scenario, defect):
    jobs, fixture, arguments = scenario
    store, plan, parent = improvement(scenario)
    if defect == "budget":
        plan = replace(plan, budget=replace(plan.budget, target_measurements=8))
    elif defect == "criteria":
        plan = replace(plan, validation=ValidationPlan("objective", {"direction": "maximize"}))
    elif defect == "evidence":
        plan = replace(plan, evidence_refs=("invented-measurement",))
    elif defect == "method":
        plan = replace(plan, method="training")
    else:
        plan = replace(plan, parent_version_id="missing-version")
    with pytest.raises((ValueError, UnknownRecordError)):
        store.submit(plan, arguments["job_id"], "campaign")
    assert jobs.repository.list_jobs("campaign") == ()
    assert not (fixture / "calls").exists()
