# Benchmark integrations

AlphaHebe ships three evaluator-owned AlphaDiana plugins for HLE-Verified,
ALE-Bench, and the SkyDiscover/EvoX problem corpus. They are deliberately
registered through `EvaluationEnvelope.imports`: AlphaDiana remains pinned and
unchanged, while benchmark answers, private seeds, and evaluator files stay on
the evaluator side of the worker boundary.

Install AlphaDiana and the base Diana dependencies first. Add the relevant
benchmark extra when ALE-Bench or EvoX Problems is used:

```bash
python -m pip install --config-settings editable_mode=compat -e './alphadiana[agents]'
python -m pip install -e '.[diana,ale-bench,evox-problems]'
```

The optional dependencies use exact upstream Git commits. A benchmark may have
additional system or Python requirements; install those from its own directory
before running it. ALE-Bench and containerized SkyDiscover evaluators also need
a working Docker installation.

## HLE-Verified

The loader defaults to the official `skylenage/HLE-Verified` dataset, its actual
`train` split, and pinned dataset revision
`0bc83643672d4f68a5f89998617a639d85e7318b`. It supports `dataset_index` or
`dataset_indices`, `max_tasks`, and optional filters for `answer_types`,
`categories`, and `verified_classes`. Set `streaming: true` for sequential
subsets; raw-index selection requires the default non-streaming mode.
Images are passed as AlphaDiana attachments. Answers remain in `ground_truth`
and are removed before the target agent receives a task.

The scorer reuses Diana's `ExactMatchScorer` for normalized exact matches and
multiple-choice labels, then uses an OpenAI-compatible semantic judge for other
exact/open answers. Inject its key through the dedicated scorer credential
channel; never put the value in YAML or source:

```python
from alphahebe.integrations.diana.execution import EvaluationEnvelope

hle = EvaluationEnvelope(
    {
        "benchmark_name": "hle_verified",
        "scorer_name": "hle_verified",
        "benchmark_config": {
            "answer_types": ["exactMatch", "multipleChoice"],
            "max_tasks": 100,
        },
        "scorer_config": {"judge_model": "gpt-5-mini"},
    },
    imports=("alphahebe.integrations.diana.benchmarks.hle_verified",),
    scorer_credential_env={"api_key": "OPENAI_API_KEY"},
    timeout_seconds=3600,
)
```

This envelope is for the preregistered terminal audit only. Do not bind it as a
search collector, return per-item verdicts to a lineage, use it for checkpoint
selection, or resubmit after unsealing. A definitive campaign must hold all
arms' committed answers and release only its aggregate after every commitment;
that campaign-level release ceremony is outside this per-execution adapter.

`scorer_credential_env` resolves the environment variable only for the private
worker request. Its value is not included in the evaluation identity or replay
configuration, and the transient request file is removed after execution.

## ALE-Bench

The loader uses the official ALE-Bench package for statements, limits, images,
and seed sets. Configure a public envelope for search and a separate private
envelope for promotion. The scorer checks both seed-set digests before every
evaluation. Only the public score should enter mutation/search feedback:

```python
common = {
    "benchmark_name": "ale_bench",
    "scorer_name": "ale_bench",
    "benchmark_config": {
        "lite_version": True,
        "problem_ids": ["ahc027"],
        "code_language": "cpp20",
        "judge_version": "202301",
    },
}

ale_search = EvaluationEnvelope(
    {**common, "scorer_config": {"evaluation_mode": "public"}},
    imports=("alphahebe.integrations.diana.benchmarks.ale_bench",),
    timeout_seconds=7200,
)
ale_promotion = EvaluationEnvelope(
    {**common, "scorer_config": {"evaluation_mode": "private"}},
    imports=("alphahebe.integrations.diana.benchmarks.ale_bench",),
    timeout_seconds=7200,
)
```

ALE-Bench permits one private evaluation per session. AlphaHebe therefore
starts a fresh official session for each scorer call and treats private mode as
held-out promotion evidence. The private seed values are never copied into the
task metadata; only their SHA-256 digest is recorded.

Public search rewards use ALE-Bench's official non-negative
`overall_relative_score`, averaged across the recorded public seeds. Only an
`ACCEPTED` result receives that reward; invalid results and evaluator failures
receive a configured finite negative score. This preserves official validity
semantics for maximizing and minimizing problems without negating unbounded
absolute costs.

Diana math harnesses may normalize `AgentResponse.answer` to the last scalar in
a long response. For this complete-program benchmark, the scorer recovers the
full fenced assistant message from Diana's existing `raw_output` field when the
answer is not itself source code.

## EvoX Problems

`evox_problems` targets the benchmark corpus in the SkyDiscover repository. It
does not import the EvoX search algorithm into AlphaHebe. Each selected problem
must provide a seed program plus either a plain Python evaluator or a
containerized evaluator. Point the envelope at a clean checkout and an exact
40-character commit:

```python
evox_search = EvaluationEnvelope(
    {
        "benchmark_name": "evox_problems",
        "scorer_name": "evox_problems",
        "benchmark_config": {
            "repository_path": "/absolute/path/to/skydiscover",
            "revision": "700711ec4c37d0be677456f66d38461310c0bcf8",
            "problems": [
                {
                    "id": "third_autocorr_ineq",
                    "path": "benchmarks/math/third_autocorr_ineq",
                    "mode": "train",
                }
            ],
        },
    },
    imports=("alphahebe.integrations.diana.benchmarks.evox_problems",),
    timeout_seconds=7200,
)
```

For final promotion, create a second otherwise-identical envelope with
`mode: test` where the evaluator supports it. AlphaHebe records digests for the
seed, configuration, and complete evaluator tree and verifies them again before
scoring. The agent receives the configured system prompt and seed source, but
not evaluator source. A dirty checkout or revision/digest mismatch fails closed.
As with ALE-Bench, complete source is recovered from Diana's `answer` when it is
already a source artifact, otherwise from a source-shaped or fenced
`raw_output`.

The current adapter handles single-file program or prompt tasks. Resolver-based,
Harbor, GPU, and multi-file tasks need a task-specific adapter and dependencies;
do not assume they are supported by this generic path.
