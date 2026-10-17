# Classic GEPA and implementation-source acceptance

Recorded 2026-09-29. These are bounded mechanism checks, not claims of benchmark
convergence, generalized quality, or support for every target runtime out of box.
Only public benchmark and constructed-fixture results are included here.

## Observation-integrity repair

An authorized diagnostic projection must not change the evaluator's ordered
batch IDs, scores or evidence references. Reversing per-example scores can leave
the mean unchanged but corrupt the GEPA frontier. Regression tests now reject
this before population updates. The classic replay schema was bumped to v4;
old sessions cannot silently resume under changed measurement semantics.

## Real Pi + official ALE-Bench

- Entry point: `examples/pi_ale_bench.py --method gepa --gepa-classic`.
- Problem `ahc027`, `cpp20`, official Docker judge; pinned GEPA commit
  `0632cdb5dcc052e690eab439e1b4a7e3e9cfe407`.
- Optimizer: Pi SDK 0.85.1, authorized `openai-codex/gpt-5.6-terra`, low reasoning.
- Four search evaluations on public seeds; two independent promotion evaluations
  on private seeds. Both promotion executions completed.
- Promotion score: baseline **398**, candidate **637**, higher is better.
- Result: `higher_promotion_score`, candidate promoted. Artifact version:
  `version-0dd435397011dec4fd834615`.

This is task-level classic batching: one problem with its public-seed aggregate,
not a claim that each ALE seed is separately minibatched. It does not validate
multi-task convergence. The native-engine differential oracle in the test suite
separately covers complementary branches, merge selection, execution ordering and
two-parent ancestry.

Initial setup failures were retained, not scored: one SDK path resolution failure
and one source-vs-installed-worker implementation-identity mismatch. Running the
installed package with explicit SDK/auth references removed that mismatch; no
identity check or scorer assertion was relaxed.

## Real multi-module source execution

- Entry point: `examples/pi_source_modules.py`, classic GEPA, same optimizer.
- Target: a constructed Python arithmetic harness, **not a target LLM**.
- Candidate boundary: immutable `main.py`; allowlisted `workflow.py` and `tools.py`.
- Three public training requests; separate promotion request kept out of model
  feedback. Independent host scoring uses actual returned values, not claimed
  scores or traces.
- Container image:
  `sha256:2f28df027ee97933edd67e16224155fa55b588131469d9661c2ff6389d13aba1`.
- Both modules changed and actually executed. Promotion correctness was **0 → 1**.
  Result: `higher_promotion_score`; candidate digest:
  `c74980bf93691f984a38d0b427b5ec192fb4f79c07af2509ae7db99939144572`.
- Repeated after the final runtime/source changes with the same accepted digest.
- Live-container regression also checks independent fresh containers, changed
  control flow plus tool behavior, and candidate exceptions remaining failures.

The target has no host mounts, credentials, network or writable root. Kernel
memory/process/CPU enforcement is preflighted. This demonstrates the Python
source adapter; it does not substitute for native JS/TS integration acceptance.

## Validation and portability

- Full local suite: **873 passed, 40 skipped**. Skips include opt-in live runtimes.
- Linux VM targeted runtime suite: **26 passed**, including actual Docker and
  real Pi SDK transport against a synthetic endpoint.
- Fresh non-editable wheel, isolated Python imports and focused GEPA/batch/source
  tests: **25 passed, 1 skipped** (no Docker image supplied in that environment).
- Ruff check/format and patch whitespace checks passed.
- Pi now checks Node >=22.19.0 before model sessions. Runtime-version probes do
  not inherit credentials; tests separately verify actual Pi process cleanup.
- Import-blocker regression loads core search, prompt/source adapters and model
  contracts with target application and AlphaApollo imports forbidden.
- Diana and Apollo submodule pins were not changed.

Company application data and derived outputs are deliberately absent from this
document and the repository. No consumer implementation was changed. Application
adapters remain responsible for declaring their supported mutation surface;
AlphaHebe does not infer that every prompt or module in a consumer is executable.
