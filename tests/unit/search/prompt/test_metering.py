# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Prompt metering enforces shared compute budgets without losing evidence."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from alphahebe.optimization.lifecycle._internal.prompt_metering import (
    MeteredLLM,
    MeteredTaskSampler,
)
from alphahebe.optimization.lifecycle.budget import (
    ComputeBudget,
    ComputeBudgetExceeded,
    ComputeMeter,
)
from alphahebe.optimization.lifecycle.contracts.prompt import TaskSample


class _EchoLLM:
    def propose(self, messages: list[dict[str, str]]) -> str:  # noqa: ARG002
        return "ok"


class _BatchLLM(_EchoLLM):
    def __init__(self) -> None:
        self.batches: list[list[list[dict[str, str]]]] = []

    def propose_batch(self, messages):  # noqa: ANN001, ANN201
        batch = list(messages)
        self.batches.append(batch)
        return [str(index) for index, _ in enumerate(batch)]


class _DeadlineAwareLLM:
    def __init__(self) -> None:
        self.timeout_s: float | None = None

    def propose_with_timeout(
        self,
        messages: list[dict[str, str]],  # noqa: ARG002
        *,
        timeout_s: float,
    ) -> str:
        self.timeout_s = timeout_s
        return "ok"


class _DeadlineAwareTaskSampler:
    def __init__(self) -> None:
        self.timeout_s: float | None = None

    def sample(self, system_prompt: str, problem: str) -> TaskSample:  # pragma: no cover
        raise AssertionError("deadline-aware path was not used")

    def sample_with_timeout(
        self,
        system_prompt: str,  # noqa: ARG002
        problem: str,  # noqa: ARG002
        *,
        timeout_s: float,
    ) -> TaskSample:
        self.timeout_s = timeout_s
        return TaskSample(completion="ok")


def test_from_config_rejects_unknown_fields() -> None:
    with pytest.raises(ValueError, match="unknown budget fields"):
        ComputeBudget.from_config({"task_calls": 7, "unknown": 99})


def test_null_wall_time_preserves_call_and_token_limits() -> None:
    clock = [0.0]
    budget = ComputeBudget.from_config(
        {"wall_time_s": None, "task_calls": 1, "reflection_calls": 1, "verify_calls": 1}
    )
    meter = ComputeMeter(budget, now=lambda: clock[0])
    clock[0] = 10**12
    assert budget.max_tokens == 2048
    assert meter.remaining_wall_time_s() is None
    meter.check_wall_time()
    for kind in ("task", "reflection", "verify"):
        meter.charge(kind)
        with pytest.raises(ComputeBudgetExceeded, match=kind):
            meter.charge(kind)
    assert meter.counts == {"task": 1, "reflection": 1, "verify": 1}


def test_null_wall_time_reaches_task_and_reflection_transports() -> None:
    meter = ComputeMeter(ComputeBudget(wall_time_s=None))
    task, reflection = _DeadlineAwareTaskSampler(), _DeadlineAwareLLM()
    assert MeteredTaskSampler(task, meter).sample("seed", "question").completion == "ok"
    assert MeteredLLM(reflection, meter, "reflection").propose([]) == "ok"
    assert task.timeout_s is None and reflection.timeout_s is None
    assert meter.counts == {"task": 1, "reflection": 1, "verify": 0}


@pytest.mark.parametrize(
    "field,value",
    [
        ("task_calls", -1),
        ("reflection_calls", True),
        ("verify_calls", 1.5),
        ("max_tokens", 0),
        ("max_tokens", False),
        ("wall_time_s", 0),
        ("wall_time_s", float("inf")),
        ("wall_time_s", float("nan")),
    ],
)
def test_from_config_rejects_invalid_values(field: str, value: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        ComputeBudget.from_config({field: value})


def test_meter_raises_when_task_cap_crossed() -> None:
    meter = ComputeMeter(ComputeBudget(task_calls=2, wall_time_s=1e9))
    meter.charge("task")
    meter.charge("task")
    with pytest.raises(ComputeBudgetExceeded, match="task"):
        meter.charge("task")
    assert meter.counts["task"] == 2


def test_check_rejects_exhausted_budget_without_charging() -> None:
    meter = ComputeMeter(ComputeBudget(verify_calls=0, wall_time_s=1e9))
    with pytest.raises(ComputeBudgetExceeded, match="verify"):
        meter.check("verify")
    assert meter.counts["verify"] == 0


@pytest.mark.parametrize("kind", ["task", "reflection", "verify"])
def test_concurrent_reservations_cannot_oversubscribe_cap(kind: str) -> None:
    meter = ComputeMeter(ComputeBudget(**{f"{kind}_calls": 7}, wall_time_s=1e9))

    def attempt() -> bool:
        try:
            meter.charge(kind)
        except ComputeBudgetExceeded:
            return False
        return True

    with ThreadPoolExecutor(max_workers=20) as executor:
        accepted = list(executor.map(lambda _: attempt(), range(100)))

    assert sum(accepted) == 7
    assert meter.counts[kind] == 7
    assert meter.audit()["active_reservations"][kind] == 0


def test_cancelled_reservation_is_audited_and_releases_capacity() -> None:
    meter = ComputeMeter(ComputeBudget(verify_calls=1, wall_time_s=1e9))
    reservation = meter.reserve("verify")
    with pytest.raises(ComputeBudgetExceeded, match="verify"):
        meter.reserve("verify")

    reservation.cancel()
    meter.charge("verify")

    assert meter.counts["verify"] == 1
    assert meter.audit()["outcomes"]["verify"]["undispatched"] == 1


def test_metered_llm_counts_each_propose() -> None:
    meter = ComputeMeter(ComputeBudget(task_calls=3, wall_time_s=1e9))
    llm = MeteredLLM(_EchoLLM(), meter, "task")
    llm.propose([])
    llm.propose([])
    assert meter.counts["task"] == 2


def test_metered_llm_charges_complete_batch_before_dispatch() -> None:
    meter = ComputeMeter(ComputeBudget(reflection_calls=2, wall_time_s=1e9))
    inner = _BatchLLM()
    llm = MeteredLLM(inner, meter, "reflection")
    batch = [[{"role": "user", "content": str(index)}] for index in range(2)]

    assert llm.propose_batch(batch) == ["0", "1"]
    assert meter.counts["reflection"] == 2
    assert inner.batches == [batch]

    with pytest.raises(ComputeBudgetExceeded, match="reflection"):
        llm.propose_batch([[{"role": "user", "content": "extra"}]])
    assert len(inner.batches) == 1


def test_metered_llm_batch_falls_back_in_order_for_non_batch_llm() -> None:
    class OrderedLLM:
        def __init__(self) -> None:
            self.seen: list[str] = []

        def propose(self, messages):  # noqa: ANN001, ANN201
            value = messages[0]["content"]
            self.seen.append(value)
            return value

    meter = ComputeMeter(ComputeBudget(reflection_calls=2, wall_time_s=1e9))
    inner = OrderedLLM()

    result = MeteredLLM(inner, meter, "reflection").propose_batch(
        [
            [{"role": "user", "content": "first"}],
            [{"role": "user", "content": "second"}],
        ]
    )

    assert result == ["first", "second"]
    assert inner.seen == ["first", "second"]
    assert meter.counts["reflection"] == 2
    accounting = meter.audit()["outcomes"]["reflection"]
    assert accounting["completed"] == 2
    assert accounting["calls_with_unknown_physical_attempts"] == 2


def test_sequential_batch_failure_audits_undispatched_work() -> None:
    class FailsSecond:
        def __init__(self) -> None:
            self.calls = 0

        def propose(self, messages):  # noqa: ANN001, ANN201, ARG002
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("provider failed")
            return "ok"

    meter = ComputeMeter(ComputeBudget(reflection_calls=3, wall_time_s=1e9))
    with pytest.raises(RuntimeError, match="provider failed"):
        MeteredLLM(FailsSecond(), meter, "reflection").propose_batch([[], [], []])

    accounting = meter.audit()
    assert accounting["logical_calls"]["reflection"] == 2
    assert accounting["outcomes"]["reflection"]["completed"] == 1
    assert accounting["outcomes"]["reflection"]["unknown"] == 1
    assert accounting["outcomes"]["reflection"]["undispatched"] == 1


def test_metered_llm_checks_complete_sequential_batch_before_dispatch() -> None:
    class RecordingLLM(_EchoLLM):
        def __init__(self) -> None:
            self.calls = 0

        def propose(self, messages):  # noqa: ANN001, ANN201
            self.calls += 1
            return super().propose(messages)

    inner = RecordingLLM()
    meter = ComputeMeter(ComputeBudget(reflection_calls=1, wall_time_s=1e9))

    with pytest.raises(ComputeBudgetExceeded, match="reflection"):
        MeteredLLM(inner, meter, "reflection").propose_batch([[], []])

    assert inner.calls == 0
    assert meter.counts["reflection"] == 0


def test_metered_llm_rejects_batch_cardinality_mismatch() -> None:
    class ShortBatch(_EchoLLM):
        def propose_batch(self, messages):  # noqa: ANN001, ANN201
            return ["only-one"]

    meter = ComputeMeter(ComputeBudget(reflection_calls=2, wall_time_s=1e9))
    with pytest.raises(ValueError, match="1 results for 2 requests"):
        MeteredLLM(ShortBatch(), meter, "reflection").propose_batch([[], []])
    assert meter.counts["reflection"] == 2


def test_wall_time_deadline_enforced() -> None:
    clock = {"t": 0.0}
    meter = ComputeMeter(ComputeBudget(wall_time_s=10.0), now=lambda: clock["t"])
    meter.charge("task")  # t=0, fine
    clock["t"] = 11.0
    with pytest.raises(ComputeBudgetExceeded, match="wall-time"):
        meter.charge("task")


@pytest.mark.parametrize("kind", ["single", "batch", "task"])
def test_deadline_between_reservation_and_dispatch_releases_capacity(kind: str) -> None:
    readings = iter((0.0, 0.0, 11.0))
    meter = ComputeMeter(
        ComputeBudget(task_calls=2, reflection_calls=2, wall_time_s=10.0),
        now=lambda: next(readings),
    )

    with pytest.raises(ComputeBudgetExceeded, match="wall-time"):
        if kind == "single":
            MeteredLLM(_EchoLLM(), meter, "reflection").propose([])
        elif kind == "batch":
            MeteredLLM(_BatchLLM(), meter, "reflection").propose_batch([[]])
        else:
            MeteredTaskSampler(_DeadlineAwareTaskSampler(), meter).sample("system", "problem")

    accounting = meter.audit()
    budget_kind = "task" if kind == "task" else "reflection"
    assert accounting["logical_calls"][budget_kind] == 0
    assert accounting["active_reservations"][budget_kind] == 0
    assert accounting["outcomes"][budget_kind]["undispatched"] == 1


def test_metered_llm_forwards_remaining_wall_time() -> None:
    clock = {"t": 3.0}
    meter = ComputeMeter(ComputeBudget(task_calls=1, wall_time_s=10.0), now=lambda: clock["t"])
    inner = _DeadlineAwareLLM()

    assert MeteredLLM(inner, meter, "task").propose([]) == "ok"
    assert inner.timeout_s == pytest.approx(10.0)


def test_metered_llm_rejects_result_completed_after_deadline() -> None:
    clock = {"t": 0.0}
    meter = ComputeMeter(ComputeBudget(task_calls=1, wall_time_s=10.0), now=lambda: clock["t"])

    class SlowLLM:
        def propose(self, messages: list[dict[str, str]]) -> str:  # noqa: ARG002
            clock["t"] = 11.0
            return "late"

    with pytest.raises(ComputeBudgetExceeded, match="wall-time"):
        MeteredLLM(SlowLLM(), meter, "task").propose([])


def test_sequential_batch_timeout_reports_deadline_and_releases_tail() -> None:
    clock = {"t": 0.0}
    meter = ComputeMeter(
        ComputeBudget(reflection_calls=2, wall_time_s=10.0),
        now=lambda: clock["t"],
    )

    class TimedOutLLM:
        def propose(self, messages):  # noqa: ANN001, ANN201, ARG002
            clock["t"] = 11.0
            raise TimeoutError("provider timeout")

    with pytest.raises(ComputeBudgetExceeded, match="wall-time"):
        MeteredLLM(TimedOutLLM(), meter, "reflection").propose_batch([[], []])

    accounting = meter.audit()
    assert accounting["logical_calls"]["reflection"] == 1
    assert accounting["outcomes"]["reflection"]["unknown"] == 1
    assert accounting["outcomes"]["reflection"]["undispatched"] == 1


def test_metered_task_sampler_forwards_remaining_wall_time() -> None:
    meter = ComputeMeter(ComputeBudget(task_calls=1, wall_time_s=9.0), now=lambda: 4.0)
    inner = _DeadlineAwareTaskSampler()

    assert MeteredTaskSampler(inner, meter).sample("system", "problem").completion == "ok"
    assert inner.timeout_s == pytest.approx(9.0)


def test_timed_out_task_retains_failure_trajectory_location() -> None:
    clock = {"t": 0.0}
    meter = ComputeMeter(ComputeBudget(task_calls=1, wall_time_s=10.0), now=lambda: clock["t"])

    class TimedOutSampler:
        def sample_with_timeout(self, system_prompt, problem, *, timeout_s):  # noqa: ARG002
            clock["t"] = 11.0
            error = RuntimeError("endpoint timeout")
            error.trajectory_location = "/tmp/failed-traj.jsonl"
            raise error

    sampler = MeteredTaskSampler(TimedOutSampler(), meter)

    with pytest.raises(ComputeBudgetExceeded, match="wall-time"):
        sampler.sample("system", "problem")
    assert sampler.trajectory_locations == ["/tmp/failed-traj.jsonl"]


def test_concurrent_task_trajectories_remain_bound_to_each_result() -> None:
    class Sampler:
        def sample(self, system_prompt: str, problem: str) -> TaskSample:  # noqa: ARG002
            return TaskSample(
                completion=f"completion-{problem}",
                trajectory_location=f"/tmp/{problem}.jsonl",
            )

    metered = MeteredTaskSampler(
        Sampler(),
        ComputeMeter(ComputeBudget(task_calls=20, wall_time_s=1e9)),
    )
    problems = [f"problem-{index}" for index in range(20)]
    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(lambda problem: metered.sample("system", problem), problems))

    assert [result.completion for result in results] == [
        f"completion-{problem}" for problem in problems
    ]
    assert set(metered.trajectory_locations) == {f"/tmp/{problem}.jsonl" for problem in problems}
