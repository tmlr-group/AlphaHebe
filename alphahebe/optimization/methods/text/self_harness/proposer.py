"""Pinned upstream Self-Harness proposer, diagnosis, and acceptance gate adapters."""

from __future__ import annotations

import concurrent.futures
import importlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from alphahebe.optimization.methods.text.self_harness.hooks import (
    PROMPT_HOOK_ALIASES,
    PROMPT_HOOKS,
    compile_hook_state,
    extract_hook_state_from_python,
    initial_hook_state,
    render_hook_surface_python,
    unwrap_nested_prompt_hooks,
)

UPSTREAM_REVISION = "2720dbb3f52283684f4b85a1065d642df1779dd8"
_SIGNATURE_TOKEN_RE = re.compile(r"^[a-z][a-z0-9_]{1,119}$")


def load_upstream(root: str | Path, *, include_diagnosis: bool = False):
    """Explicitly admit a clean pinned Self-Harness checkout without mutating it."""
    checkout = Path(root).resolve(strict=True)
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=checkout, text=True
    ).strip()
    if revision != UPSTREAM_REVISION:
        raise ValueError("Self-Harness checkout differs from the reviewed revision")
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=checkout, check=True)
    targets: list[tuple[str, str]] = [
        ("proposer/src", "self_harness_proposer.multi_proposer"),
        ("acceptance/scripts", "run_acceptance_gate"),
    ]
    if include_diagnosis:
        targets.extend(
            [
                ("diagnosis/src", "self_harness_diagnosis.trace"),
                ("diagnosis/src", "self_harness_diagnosis.integrated"),
                ("diagnosis/src", "self_harness_diagnosis.tb2"),
            ]
        )
    modules: dict[str, Any] = {}
    for directory, name in targets:
        path = str(checkout / directory)
        if path not in sys.path:
            sys.path.insert(0, path)
        module = importlib.import_module(name)
        if not Path(module.__file__).resolve().is_relative_to(checkout):
            raise ValueError(f"Self-Harness module {name!r} was imported outside checkout")
        modules[name] = module
    if include_diagnosis:
        return (
            modules["self_harness_proposer.multi_proposer"],
            modules["run_acceptance_gate"],
            modules["self_harness_diagnosis.trace"],
            modules["self_harness_diagnosis.integrated"],
            modules["self_harness_diagnosis.tb2"],
        )
    return modules["self_harness_proposer.multi_proposer"], modules["run_acceptance_gate"]


class _UnwrappingLLM:
    """Normalize proposer JSON responses before upstream hooks.py wraps them."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def invoke(self, messages: list[dict[str, Any]]) -> str:
        response = self._inner.invoke(messages)
        if isinstance(response, str):
            return unwrap_nested_prompt_hooks(response)
        content = getattr(response, "content", None)
        if isinstance(content, str):
            return unwrap_nested_prompt_hooks(content)
        return unwrap_nested_prompt_hooks(str(response))


def _repo_stratum(task_id: str) -> str:
    raw = task_id.removeprefix("swe_")
    if "__" in raw:
        return raw.split("__", 1)[0]
    return raw.split("-", 1)[0]


def _normalize_trace_messages(trajectory: list[dict[str, Any]]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    for msg in trajectory:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "").lower()
        mtype = str(msg.get("type") or "").lower()
        content = msg.get("content")
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False) if content is not None else ""
        if role in {"user", "human"}:
            messages.append({"type": "human", "content": content})
        elif role in {"assistant", "ai"}:
            raw_calls = msg.get("tool_calls") or []
            if isinstance(raw_calls, str):
                try:
                    raw_calls = json.loads(raw_calls)
                except json.JSONDecodeError:
                    raw_calls = []
            norm_calls = []
            if isinstance(raw_calls, list):
                for call in raw_calls:
                    if not isinstance(call, dict):
                        continue
                    name = str(call.get("tool") or call.get("name") or "").strip()
                    args = call.get("input") if "input" in call else call.get("args")
                    if name:
                        norm_calls.append(
                            {"name": name, "args": args if isinstance(args, dict) else {}}
                        )
            messages.append({"type": "ai", "content": content, "tool_calls": norm_calls})
        elif role in {"tool", "tool_result"} or mtype == "tool_result":
            name = str(msg.get("name") or msg.get("tool") or "")
            status = "error" if msg.get("is_error") else "ok"
            messages.append({"type": "tool", "name": name, "status": status, "content": content})
    return messages


def _fallback_diagnosis(payload: dict[str, Any], trace_mod: Any, reason: str) -> dict[str, Any]:
    kind = trace_mod.terminal_failure_kind(payload)
    summary = trace_mod.terminal_verifier_summary(payload)
    token = kind if _SIGNATURE_TOKEN_RE.match(kind) else "unknown_failure"
    mechanism = "solver_timeout_or_no_patch" if kind == "agent_timeout" else "unclassified_failure"
    return {
        "format": trace_mod.TRACE_CAUSAL_DIAGNOSIS_FORMAT,
        "trace_id": str(payload.get("id", "")),
        "status": "failed",
        "failure_message": payload.get("failure_message"),
        "terminal_failure_kind": kind,
        "terminal_failure_summary": summary,
        "verifier_evidence": trace_mod.verifier_evidence_from_payload(payload),
        "causal_summary": summary or reason,
        "analysis": [
            {
                "stage_id": 1,
                "incorrect_step_ids": [],
                "unuseful_step_ids": [],
                "reasoning": f"Fallback diagnosis ({reason}): {summary}",
                "terminal_link": "direct",
                "causal_weight": "root_cause",
                "selected_step_recovered": False,
                "terminal_cause": token,
                "criticality": "root_cause",
                "agent_mechanism": mechanism,
                "missed_oracle": "",
            }
        ],
    }


def build_causal_diagnosis_brief(
    *,
    training_repeats: list[list[dict[str, Any]]],
    trace_mod: Any,
    integrated_mod: Any,
    diag_llm: Any,
    model_name: str,
    max_workers: int = 1,
) -> dict[str, Any]:
    """Run upstream per-trace causal diagnosis and cross-case clustering on train data."""
    outcomes = []
    payloads: dict[str, dict[str, Any]] = {}
    stats = {"total": 0, "passed": 0, "failed": 0, "timed_out": 0, "empty_patch": 0}

    for rep_idx, examples in enumerate(training_repeats, start=1):
        for ex in examples:
            tid = str(ex["task_id"])
            case_id = f"{tid}__r{rep_idx}"
            passed = ex.get("score") == 1.0 or ex.get("status") == "passed"
            stats["total"] += 1
            stats["passed" if passed else "failed"] += 1
            if ex.get("timed_out"):
                stats["timed_out"] += 1
            if ex.get("empty_patch"):
                stats["empty_patch"] += 1
            failure_msg = str(ex.get("failure_message") or ex.get("candidate_error") or "")
            if not passed and not failure_msg:
                if ex.get("timed_out") and ex.get("empty_patch"):
                    failure_msg = "Solver timed out without producing a patch."
                elif ex.get("empty_patch"):
                    failure_msg = "Solver exited with an empty patch."
                else:
                    failure_msg = "Candidate failed train verification."
            outcomes.append(
                integrated_mod.DiagnosisOutcome(
                    case_id=case_id,
                    split="train",
                    stratum=str(ex.get("stratum") or _repo_stratum(tid)),
                    status="passed" if passed else "failed",
                    failure_message=failure_msg or None,
                )
            )
            if not passed:
                if isinstance(ex.get("trace_payload"), dict):
                    payloads[case_id] = ex["trace_payload"]
                else:
                    payloads[case_id] = {
                        "id": case_id,
                        "status": "failed",
                        "task_description": str(ex.get("problem") or ""),
                        "failure_message": failure_msg,
                        "verifier_evidence": {
                            "rewards": {"reward": float(ex.get("score") or 0.0)},
                            "terminal_summary": failure_msg,
                            "agent": {
                                "timed_out": bool(ex.get("timed_out")),
                                "empty_patch": bool(ex.get("empty_patch")),
                                "exit_code": ex.get("exit_code"),
                                "wall_time_sec": ex.get("wall_time_sec"),
                            },
                        },
                        "outputs": {
                            "messages": _normalize_trace_messages(ex.get("trajectory") or [])
                        },
                    }

    diagnoses: dict[str, dict[str, Any]] = {}
    fallback_count = 0
    failed_items = list(payloads.items())
    if failed_items:
        cfg = trace_mod.DiagnosisConfig(
            model_reference=model_name, timeout_s=180.0, retries=2, strict=False
        )

        def _run_one(case_id: str, payload: dict[str, Any]) -> tuple[str, dict[str, Any], bool]:
            try:
                res = trace_mod.build_causal_trace_diagnosis(payload, llm=diag_llm, config=cfg)
                if isinstance(res, dict) and res.get("analysis"):
                    return case_id, res, False
                return case_id, _fallback_diagnosis(payload, trace_mod, "empty analysis"), True
            except Exception as exc:
                return (
                    case_id,
                    _fallback_diagnosis(payload, trace_mod, f"{type(exc).__name__}: {exc}"),
                    True,
                )

        pool_size = max(1, min(int(max_workers), len(failed_items)))
        if pool_size == 1:
            for cid, pl in failed_items:
                _, diag, used_fb = _run_one(cid, pl)
                diagnoses[cid] = diag
                fallback_count += int(used_fb)
        else:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=pool_size, thread_name_prefix="self-harness-diag"
            ) as pool:
                futs = [pool.submit(_run_one, cid, pl) for cid, pl in failed_items]
                for fut in concurrent.futures.as_completed(futs):
                    cid, diag, used_fb = fut.result()
                    diagnoses[cid] = diag
                    fallback_count += int(used_fb)

    clusters = integrated_mod.build_verifier_causal_clusters(
        outcomes=outcomes,
        load_diagnosis=lambda outcome: diagnoses.get(outcome.case_id),
    )
    brief_lines = integrated_mod.render_verifier_causal_brief(outcomes=outcomes, clusters=clusters)
    header = [
        "## Train Execution Summary",
        "",
        f"- Train evaluations: `{stats['passed']}/{stats['total']}` passed, "
        f"`{stats['failed']}` failed",
        f"- Solver timeouts: `{stats['timed_out']}` | Empty patches: `{stats['empty_patch']}`",
        "",
    ]
    brief_text = "\n".join([*brief_lines[:4], "", *header, *brief_lines[4:]]) + "\n"
    return {
        "stats": stats,
        "cluster_count": len(clusters),
        "fallback_count": fallback_count,
        "clusters": [
            {
                "signature": list(cluster["signature"]),
                "count": len(cluster["records"]),
                "cases": [rec["outcome"].case_id for rec in cluster["records"]],
            }
            for cluster in clusters
        ],
        "brief": brief_text,
    }


class SelfHarnessPromptProposer:
    """Adapter around upstream generate_multi_proposals over 1 or 5 literal-return prompt hooks."""

    def __init__(
        self,
        upstream: Any,
        llm: Any,
        *,
        identity: dict[str, Any],
        max_slot_attempts: int = 4,
        multi_hook: bool = True,
        harness_overview: str | None = None,
    ) -> None:
        if type(max_slot_attempts) is not int or max_slot_attempts < 1:
            raise ValueError("max_slot_attempts must be a positive integer")
        if type(multi_hook) is not bool:
            raise TypeError("multi_hook must be a boolean")
        self.upstream = upstream
        self.llm = _UnwrappingLLM(llm)
        self.max_slot_attempts = max_slot_attempts
        self.multi_hook = multi_hook
        self._allowed_hooks = PROMPT_HOOKS if multi_hook else ("build_system_prompt",)
        self._harness_overview = harness_overview or (
            "Agent solving repository tasks with fixed model weights, tools, runtime, and "
            "evaluator. Supported prompt hooks compile in order into the system prompt."
        )
        self.identity = {
            "upstream_revision": UPSTREAM_REVISION,
            "llm": identity,
            "max_slot_attempts": max_slot_attempts,
            "surface_mode": "upstream-5-prompt-hooks.v1" if multi_hook else "single-prompt-hook.v1",
            "prompt_hook_unwrap": "v2",
        }

    def propose(
        self,
        *,
        iteration: int,
        system_prompt: str,
        training: list[list[dict[str, Any]]],
        candidate_count: int,
        hooks: dict[str, str] | None = None,
        diagnosis_brief: str | None = None,
        prior_observations_text: str = "",
    ) -> list[dict[str, Any]]:
        hook_state = dict(hooks) if hooks is not None else initial_hook_state(system_prompt)
        surface_py = render_hook_surface_python(hook_state, allowed_hooks=self._allowed_hooks)
        diagnosis = (
            diagnosis_brief
            if diagnosis_brief is not None
            else json.dumps({"round": iteration, "train_evidence": training}, ensure_ascii=False)
        )
        hooks_hint = ", ".join(f"`{hook}`" for hook in self._allowed_hooks)
        request = self.upstream.MultiProposerRequest(
            diagnosis=diagnosis,
            surfaces=(self.upstream.EditableSurface("baseline", "python", "baseline", surface_py),),
            route_count=candidate_count,
            max_slot_attempts=self.max_slot_attempts,
            harness_overview=self._harness_overview,
            surface_hints=(
                f"Supported mechanism_family: `prompt_instruction` ONLY. "
                f"Supported exact_hook choices: {hooks_hint}. "
                "Edit exactly one hook per candidate with concise plain-text instructions "
                "(do not nest Python `def` code inside candidate_values). "
                "Preserve passing train cases; selection/heldout evidence is unavailable."
            ),
            current_eval_observations=prior_observations_text,
        )
        proposals: list[dict[str, Any]] = []
        for bundle in self.upstream.generate_multi_proposals(llm=self.llm, request=request):
            if bundle.metadata.get("selection_decision") == "decline":
                proposals.append(
                    {
                        "declined": True,
                        "proposal_id": bundle.proposal_id,
                        "decline_reason": bundle.metadata.get("decline_reason", ""),
                    }
                )
                continue
            raw_hook = str(bundle.metadata.get("exact_hook") or "").strip().lower()
            canon_hook = PROMPT_HOOK_ALIASES.get(raw_hook)
            if canon_hook not in self._allowed_hooks:
                raise ValueError(f"Unsupported hook {raw_hook!r} for configured prompt surface")
            parsed_hooks = extract_hook_state_from_python(
                bundle.values["baseline"], allowed_hooks=self._allowed_hooks
            )
            full_hooks = {hook: hook_state.get(hook, "") for hook in PROMPT_HOOKS}
            full_hooks.update(parsed_hooks)
            compiled = compile_hook_state(full_hooks)
            proposals.append(
                {
                    "declined": False,
                    "system_prompt": compiled,
                    "hooks": full_hooks,
                    "exact_hook": canon_hook,
                    "selected_cluster": bundle.selected_cluster,
                    "proposal_id": bundle.proposal_id,
                    "mechanism": bundle.mechanism,
                    "summary": bundle.summary,
                }
            )
        return proposals
