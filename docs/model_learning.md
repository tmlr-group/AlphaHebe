# SFT / GRPO integration — work in progress

This feature branch is not yet a runnable training release. Contract tests or
initializing the training submodule do not establish numerical SFT/GRPO support.

## Ownership

- AlphaHebe chooses algorithm, training tasks, group size, sampling settings,
  budgets and candidate model promotion.
- AlphaDiana executes all target harness sampling and scoring, including grouped
  GRPO sampling. Held-out promotion evaluation is separate from training rewards.
- AlphaApollo provides the actual SFT/GRPO trainer and its pinned verl. Its native
  agent trajectory collector must not replace Diana's sampling path.

## Current implementation surface

- `search/model/sampling.py`: policy fingerprints, bounded sampling plans, native
  token turns and complete group validation. Both algorithms reject missing,
  duplicate or stale samples; GRPO additionally requires multiple samples and
  aligned behavior log probabilities.
- `integrations/diana/sampling.py`: training-owned sampling envelopes and projection
  of explicitly token-native records. Ordinary text-only or quantized evaluation
  traces are rejected, not retroactively converted into native training tokens.
- Diana's existing isolated worker and native Runner/scorer are reused. Only
  generated tokens and training scores cross into training batches, not raw gold
  labels, scorer rationale or other protected fields from evaluation records.

Harnesses must explicitly implement the capture contract and attest the actual
loaded policy/tokenizer/sampling settings. Merely echoing requested identities is
not proof. The native harness bridge, numerical trainers, model checkpoint
lifecycle and full end-to-end validation are still pending.

## Optional dependency policy

Apollo is pinned at `6d1be0e1fe3b5235b10554b0ab2ad5fef06e8aae`; its own verl gitlink
is `74cebc50d424d91a0de967291cf070907c05a47b`. Initialize the optional training
source with `git submodule update --init --recursive alphaapollo` only when needed.
Ordinary Hebe installation and Diana CI initialize only `alphadiana` and do not
require private Apollo checkout permission or a second independent verl pin.

Training must use an isolated environment with verified import origins. In
particular, the pinned Apollo distribution also contains its older `alphahebe`
package: do not install its wheel over the standalone Hebe installation. The
training bootstrap must prove that it runs standalone Hebe, pinned Apollo and
pinned verl without replacing user packages or changing upstream code.

## Required completion evidence

Real SFT must update weights and reload its checkpoint through Diana. Real GRPO
must perform multiple sample/update rounds, use updated policy weights for the
next Diana group, and agree with the pinned trainer's group/mask/loss semantics.
Both paths need durable model lineage, independent promotion, failure cleanup,
new-process reload/replay, full regression tests and documented runnable examples.
CI completion is not a gate; self-tests on the final commit are required.
