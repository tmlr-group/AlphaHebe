# Caller-owned text editing requirements

`AgentWorkflowOptimizer(edit_policy=...)` accepts an optional generic contract.
The task binding decides which mutable files are text instructions and supplies
its editing guidance. AlphaHebe has no default preserve-rules instruction, no
business-specific rule taxonomy, and no restrictions on undeclared files.
`WorkflowTask.edit_policy` carries the same contract through the pipeline.
Classification and Diana binding options, and workflow candidate factory results,
may provide `edit_policy`.

```python
edit_policy = {
    "text_files": ["instructions.txt"],
    "rewrite_fraction": 0.30,
    "instructions": "Prefer focused additions and changes. Explain removals.",
}
```

Named files must belong to the mutable artifact. Omitting the contract leaves
all editing behavior unchanged. A configured contract is included in durable
run identity, `read_state`, and `read_candidate`; caller instructions also enter
the optimizer system message. A changed contract cannot silently resume an old run.

Proposal and revision tools accept optional `edit_justifications`, keyed by the
declared file path. An explanation becomes required for a pure nonblank line
deletion not found verbatim elsewhere in the candidate, or when the unmatched
fraction of the parent's characters reaches `rewrite_fraction`. Additions alone
do not trigger the latter check. This is a textual screening heuristic, not a
minimum-length rule or proof that requirements were preserved. Small replacements
may change meaning without triggering it; callers must state the intended policy.

```json
{
  "instructions.txt": {
    "affected_requirements": "The date-selection instruction changes.",
    "reason": "The training evidence distinguishes validity and publication dates.",
    "replacement_or_why_safe": "Use the effective date; retain the location check.",
    "evidence_ids": ["training/1"]
  }
}
```

Every reference must belong to that exact diagnosis's authorized training
evidence. Invalid explanations reject the tool call before storing the candidate;
the optimizer can correct the submission. This checks explanation structure and
reference membership, not the truth of the explanation. It introduces no held-out
feedback or extra evaluator/model calls.

Each accepted edit retains parent/candidate hashes, text sizes, textual changes
and its explanation in `edit_audit`. Audits use the adapter's actual stored text
view, so equivalent JSON formatting does not count as a rewrite. Revisions compare against their actual source
version, not the original seed. GEPA and Meta-Harness use the same proposal/revision
check; scoring, admission, component scheduling and workflow/tool scope do not
change. Native GEPA merging reuses previously stored component texts and does not
generate new textual edits; their original proposal audits remain in history.
