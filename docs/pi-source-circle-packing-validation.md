# Native Pi source RSI: Circle Packing validation

This is an engineering integration result, not an optimization-quality claim.
It validates the source recipe described in [the guide](pi-source-program-recipes.md).

## Actual run

- Run: `codex-medium-pi-source-circle-v3-20261027`.
- macOS, existing Codex login, exact `gpt-6-luna`, `medium` for both optimizer
  and target; pinned Pi SDK and AlphaDiana. No container, VM, GPU or downloads.
- One Meta-Harness iteration, four search measurements, then two independent
  promotion measurements. All six Diana executions completed.
- A single launchd-owned process ran from 2026-10-27 14:15:46 to 14:22:30 UTC,
  exited zero and released all owned native processes.
- Source implementation snapshot: `6cf2322`; initial five-file harness Git
  revision: `81a78aa9bd4c91523a037ebfe37e8f41e682abbf`.
- Runtime implementation digest:
  `f29b1f222e8200b13e57210afadd37c07b96a3d0905da1d31e43793ad3d11aa9`.
  Subsequent fixture/documentation changes do not change its 237 packaged
  runtime files or the retained experimental source.

## Evidence of real source execution

The optimizer changed `main.mjs` to pass draft state into `workflow.mjs`.
The new workflow conditionally invokes a second real `session.prompt`, supplying
the public task and first tool-submitted program for review. It is an executable
control-flow change, not a comment, marker or prompt-string-only edit.

The changed-source execution
`execution-cef248d627e8d1a03d7ef00a` made four trusted model calls, with context
message counts `[1, 3, 5, 7]`. The third call contains the new review request and
the actual first draft. Its revised program differs from that draft:

| Program | SHA256 |
| --- | --- |
| First tool draft | `d8896f48414e934c7eef051d1bf7e302f3c0e3ef2f61fbb396db48ef7756d5de` |
| Revised program | `fa7834b19416dfae96323dfb1af56aca2ffc8277f9265e744cfbca02e6022d58` |
| Final submission and original verifier input | Same revised-program hash |

Source CAS, actual runtime/model receipts, final answer and scorer input were
checked together. Candidate logs and source hashes alone were not treated as
semantic execution proof. The original evaluator digest remained
`672e8f36b18855d721ae3d7adc53883bb97050f2174b95793d306c1c8fbdd6f9`.

## Result and selection

The changed workflow's generated packing was invalid under the original
verifier (`validity=0`, score `0`). Its execution completed normally; an invalid
packing is not a fabricated successful solution or a runtime failure.

Search retained the baseline. The independent final comparison consequently
reexecuted **baseline bytes on both sides**, with scores `0.9766166631992965`
and `0`. Its recorded outcome was `no_change`, not promotion. These stochastic
samples do not establish a quality gain, and the final comparison must not be
described as rejecting the changed source. The retained source/export is the
actual baseline CAS version `version-8503e3978af10328bc34bcc8`.

## Resume and rollback

- Sealed resume passed on the untouched completed run, with optimizer, source,
  network/model and Diana evaluation dispatch forbidden. Canonical SQLite rows,
  CAS/evidence, results and selected export bytes remained unchanged. Four real
  bounded local Seatbelt canaries ran; these are not model/benchmark calls.
- Rollback passed in a **separate non-hardlinked repository copy**. Because the
  scientific run retained baseline, only the copy manually selected the already
  executed changed candidate as an explicitly labeled restoration rehearsal.
  It then restored baseline source bytes/modes and the current-version pointer,
  retaining the candidate backup. Retrying the same restore key appended no
  events or selections.
- Rollback added no model calls, evaluations, artifact versions or promotions;
  the original scientific run was unchanged. This checks restoration APIs and
  bytes, not reexecution of restored code or interrupted in-flight recovery.

## Repairs found during acceptance

Earlier attempts are retained and are not counted as completed acceptance:

1. The seed required a tool draft although the model returned a normal terminal
   Python answer. `f0209d1` added successful-final-text collection while keeping
   error, aborted and truncated responses rejected.
2. A saved first-turn draft overrode a later review's final text. `6cf2322` binds
   drafts to matching successful tool calls in the latest explicit user turn.
3. The constructed integration provider also mistook historical tool results
   for a current-turn submission. `1c37af1` fixes that fixture and asserts exact
   second-turn program bytes; it does not change production execution.

The read-only owner audit initially assumed a non-nested executor identity;
that external helper was corrected to validate the actual pipeline leaf. The
original failed report and corrected report are retained separately. No product
guard or protected evaluator was relaxed to produce passing evidence.
