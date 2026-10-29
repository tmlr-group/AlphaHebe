# Optional diagnosis-guided optimization

Install the pinned Diana checkout and optional dependencies:

```bash
git submodule update --init alphadiana
python -m pip install --config-settings editable_mode=compat -e ./alphadiana -e '.[diana,gepa,adamast]'
```

Path-based editable installation avoids the enclosing submodule directory
shadowing the actual Diana package. Core Hebe imports require neither AdaMAST
nor Apollo. The provider checks the installed AdaMAST version before use.

Add this block to `optimizer` in an existing
`python -m alphahebe.integrations.diana.optimize` configuration:

Diagnosis supports GEPA and Meta-Harness. AFlow rejects this option before
creating run output or making model calls.

```json
{
  "diagnosis": {
    "provider": "openai",
    "model": "your-judge-model",
    "max_trace_chars": 12000,
    "max_output_tokens": 2048,
    "limits": {
      "min_distinct_tasks": 2,
      "max_codes": 5,
      "max_chars": 6000,
      "max_evidence_chars": 400
    }
  }
}
```

Set provider credentials through the provider's environment (for OpenAI-compatible
services, `OPENAI_API_KEY` and `OPENAI_BASE_URL`). Never put keys in configuration.
An optional `taxonomy_path` selects a complete flat taxonomy JSON document with
`status: accepted` and unique code `id`, `name`, and `description` fields. Paths
are relative to the CLI configuration file. Omit it to use AdaMAST's built-in
initial taxonomy. The imported document's digest and the endpoint identity bind
resume. Editing the taxonomy requires a new optimization run.

```text
Hebe search trial -> Diana solver + search scorer -> recorded execution
                                                   |
                           public problem/messages only
                                                   v
                     frozen AdaMAST judge -> exact evidence validation
                                                   |
                           durable diagnosis journal + bounded summary
                                                   v
                       existing GEPA reflection / Meta-Harness proposal
                                                   |
                             candidate -> independent Diana promotion
                                                   |
                               Hebe scalar selection + durable history
```

Diagnosis sees all public messages of each search task, including native reasoning
and canonical tool calls/results. It does not receive search scores, answers,
scorer explanations, metadata or promotion records. Existing search feedback
still contains authorized search scores and bounded task traces for the optimizer.
`TrainingFeedback.diagnostic_traces` reads the complete recorded public trace;
`DiagnosisFeedback` requires this explicit trace provider. Reflection continues
to use the separate clipped projection, including its truncation markers.
Text and tool arguments are untrusted observations, not recursively sanitized
content. JSON encoding prevents newlines in model text forging event anchors.
Diana's single-solver projection cannot establish multi-agent coordination, so
MAST-6 through MAST-10 are explicitly inapplicable here.

Only repeated codes across distinct problem text count as recurring failures.
Repeated samples of the same problem do not inflate that count. Quotes must
resolve to one exact exported event. Taxonomy identity, complete trace coverage
and evidence offsets are rechecked before summary construction.

`private/diagnosis-calls.json` records inputs, reports, the exact consumed summary
and fallback state. `private/diagnosis/iterations/` retains taxonomy, rejected
judgments and lifecycle evidence. Backend errors stay out of reflection input.
A failed/unavailable judge produces explicit fallback; a partially successful
batch retains its partial status. Invalid execution provenance or malformed
public traces stop optimization. Interrupted pending dispatches block resume
instead of silently repeating a paid call.

Use the existing `--resume` flag. Completed calls are reused without new judge
requests. Diagnosis calls are additional to optimizer model-call accounting.
The search feedback projection version binds resume too; runs created with a
different projection require a new run rather than replaying changed inputs.
`max_trace_chars` and `max_output_tokens` bound each judgment, not total spend.
The adapter records judge call count and wall time; upstream's text-only provider
interface does not expose token/currency usage. Trace inputs over the configured
limit are recorded as failures rather than silently truncated.

`alphahebe.search.diagnosis.DiagnosisContextLLM` remains the programmatic option
for callers supplying an already validated fixed `OptimizationContext` to prompt
search. The workflow CLI uses per-trial feedback, so candidate diagnoses remain
associated with the candidate that produced them.

For migration attribution, test limits and outstanding experiments, see
[Apollo #441 migration](migrations/apollo-441.md).
