# Selected model lifecycle acceptance

The S2/S10 applicability decision retains two existing Diana-backed lifecycle
recipes, SFT and GRPO. The former standalone SFT acceptance utility is retired;
these notes preserve the original qualification context. The recipes test changed weights,
durable versions, independent evaluation, selected-model loading and supported
baseline reload. They do not qualify model quality, distributed execution or
every optional training backend.

## Process ownership and replay

`backends.verl.runtime.jobs` and `integrations.diana.execution` use the public Core
`alphacore.execution.owned_process.run_process_group` operation. Core retains the
child identity until the final group signal, then reaps and verifies absence.
Training allows ten seconds for leader shutdown; Diana uses zero grace. Both
retain their separate native-container/source-process cleanup in `finally`.
Detached descendants require those separate owners. Unconfirmed cleanup fails;
neither a completed leader nor a free process identifier proves cleanup.

The selected lifecycle recipe exports the last candidate, the model actually
selected by the promotion decision, and the preserved baseline. A fresh CPU
consumer loads them in that order and checks actual tensor hashes as well as
version and policy identities. A retained baseline is a valid decision. This is
checkpoint reload and baseline rollback/readback, not a hot deployment switch or
a new promotion decision. The fixed controller selects only the last candidate
or baseline; intermediate checkpoints remain in history.

Replay uses `DianaModelEvaluator.replay` directly, with a reopened repository and
JSON-loaded specification. Its driver remains in the owner process; its actual
model worker is fresh. Reports explicitly distinguish these identities. A scoped
240-second, main-thread real-time timer raises through worker cleanup, refuses an
already-active timer, and restores the prior inactive timer and handler. No CLI
package is required solely to launch replay. Independent fresh-history acceptance
remains a separate check.

## Linux/NVIDIA handoff

Use exact installed Core/Hebe/Diana wheels from the validated final offline
combination, including the new Core owner and matching Hebe consumers. Bind the
reviewed Diana pin/anchor, interpreter origins and complete wheel RECORDs before
and after execution. Validate/export candidate combinations with the canonical
combination tool; do not pass an unapproved candidate to the approved-only fetcher.

Copy exactly `verify_lifecycle.py`, `verify_sampling.py` and `verify_grpo.py` from
the same frozen `examples/model_opt_methods/` revision into a test-only directory
without first-party package source. Preserve their hashes. Run from a neutral
working directory with `PYTHONPATH` and `PYTHONHOME` unset. A bare `python -I
script.py` hides the required sibling imports and is not this recipe.

Freeze Python 3.10–3.12 and the clean verl checkout
`1876b06d0a3e4e71e06230be10af14492ca8a75b`. Record actual compatible Torch,
CUDA driver/runtime, FlashAttention and Transformers versions and import/ABI
preflight; GRPO also needs its Ray/vLLM closure. Select one idle NVIDIA GPU and a
new private output directory per job. Tiny weights, tokenizer and public prompts
are generated locally; no model Hub access is required.

```sh
env -u PYTHONPATH -u PYTHONHOME CUDA_VISIBLE_DEVICES="$GPU" "$SFT_PYTHON" "$RECIPE_DIR/verify_lifecycle.py" sft "$NEW_SFT_OUTPUT"
env -u PYTHONPATH -u PYTHONHOME CUDA_VISIBLE_DEVICES="$GPU" "$GRPO_PYTHON" "$RECIPE_DIR/verify_lifecycle.py" grpo "$NEW_GRPO_OUTPUT"
```

Keep the existing phase limits: training 900 seconds, sampling/evaluation 180,
fresh consumer reload 180 and replay 240. These are not an overall deadline;
bounded cleanup is additional. Preserve complete private logs, training receipts,
checkpoint exports, linked evaluation history and `evidence.json`, including
failures. Require actual parameter changes and selected/baseline tensor readback.
GRPO additionally requires the two ordered rounds, baseline first policy,
distinct second policy and final updated policy, plus the existing numerical
reward/group/mask/advantage/logprob oracle. The standalone `verify_sft.py` and
`verify_grpo.py` launchers are not selected duplicate jobs; lifecycle imports only
the latter's numerical and policy checks.

## Local validation and remaining gates

The focused Python 3.10 source gate covered 94 unique cases: 14 recipe CPU/real
process cases, 26 training-job cases, 42 Diana execution cases, one native cleanup
composition case and 11 mock-job lifecycle cases. The first run preserved 19
execution failures caused by a frozen source parent and older installed worker;
the identity guard refused that mismatch. A source overlay confined to the
disposable test environment aligned both with the unchanged snapshot, and all
42 execution cases passed. The other 52 cases already passed. This is source
validation, not installed-wheel or GPU acceptance.

Independent review accepted the runtime/recipe changes. The seven actual native
harness cases retain their original assertions; their timeout injection now
waits for an observed live container inside Core's owned callback, before final
reaping. Their actual run, the six other native consumer cases, final installed
full suites and the two destination GPU recipes remain separate gates.

DPO and Megatron retain their explicit CPU tensor/admission, installed
import/alias/resource and provider composition obligations. This applicability
decision grants no new native/GPU
qualification and does not close research issues 51–54 or pending Linux isolation
checks.
