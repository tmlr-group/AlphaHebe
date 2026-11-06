# Standalone tiny SFT acceptance

This is the concrete `standalone-sft-tiny-cuda` handoff for issue #69. It selects
the existing native SFT implementation through
`alphahebe.improvement_service.api.run_off_policy`; it introduces no trainer.
The [profile](../../configs/acceptance/standalone-sft-tiny-cuda.json) and
[script](../../scripts/accept_standalone_sft.py) prepare four static red/blue
conversation rows and a locally initialized one-layer Llama (hidden size 32,
seed 19). No model download, Diana sampling, Apollo runtime, paid service, LoRA
or optimizer continuation is involved.

`prepare` constructs the tokenizer/model and Parquet file, checks token bounds,
round-trips the four rows, and composes the existing public packaged `sft` recipe.
It records file hashes and actual preparation dependency versions. It performs
no optimizer step and makes no CUDA acceptance claim. The preparation output is
portable: training paths are relative to that output, which is the child's
working directory. Transfer it without editing `prepared.json`, the profile,
model, data or composed config, along with the exact script revision.
Preparation publishes the initial model manifest. Runtime admission resolves
that publisher-owned directory and checks its layout without hashing weights.
Data, configuration, script and installed-provider integrity checks remain active.
Preparation also constructs the pinned native `MultiTurnSFTDataset` and verifies
four bounded, nonempty supervision masks without importing the trainer.

## Provision an explicit standalone environment

Use the reviewed combination and matching wheelhouse for the selected delivery.
The Core tool supports an offline candidate combination during review; an
approved artifact fetch does not authorize an arbitrary candidate provider.
Export only Core/Hebe and keep the unselected Alpha constraints intact:

```bash
python "$CORE_CHECKOUT/scripts/package_combination.py" validate "$MANIFEST" \
  --wheelhouse "$WHEELHOUSE" --packages alphacore,alphahebe --report validate.json
python "$CORE_CHECKOUT/scripts/package_combination.py" export "$MANIFEST" \
  --wheelhouse "$WHEELHOUSE" --packages alphacore,alphahebe --output first-party.txt
"$PYTHON" -m pip install --no-index --no-deps -c first-party.txt alphacore alphahebe
```

`PYTHON` must name a new, explicitly provisioned environment. Do not install
Apollo or Diana into this profile. Ordinary preparation dependencies are Torch,
Transformers, tokenizers, PyArrow, Hydra and OmegaConf, plus their required
dependencies. The packaged recipe also needs the pinned verl configuration
resources. Reuse the measured Mac profile for preparation; it is not a Linux
CUDA dependency lock.

Real training requires Linux, one explicitly selected CUDA GPU with BF16
support, and verl imported from the clean Git checkout pinned in
`alphahebe.backends.verl/pin.json` (currently
`1876b06d0a3e4e71e06230be10af14492ca8a75b`). An installed verl wheel alone does
not satisfy this source admission. Provision that ordinary trainer deliberately,
then verify its Git HEAD and clean status. Do not bypass `verify_runtime()` or
install first-party provider source checkouts.

The selected engine loads FP32 master model weights, uses BF16 FSDP parameters
with FP32 reduction/buffers, disables torch compilation and LoRA, and keeps the
native remove-padding path. This path requires a working FlashAttention build.
The script calls the existing `verify_runtime()` and `preflight_training("sft")`
before dispatch: they check the real source pin and import the actual
FlashAttention/trainer dependency stack. CUDA, Torch, FlashAttention, driver and
device compatibility are **server provisioning prerequisites**, not verified
claims or a speculative version matrix in this guide. Record the actual
environment inventory and preflight result on that server.

## Prepare on Mac; run only in the admitted Linux profile

From an exact Hebe checkout used only to supply the script and profile:

```bash
"$PYTHON" -I scripts/accept_standalone_sft.py prepare "$NEW_FIXTURE_DIRECTORY"
```

The environment must already contain independently installed Core/Hebe and the
ordinary preparation dependencies. This command must produce `prepared.json`
with `training_executed: false` and `gpu_acceptance: false`. Existing output
directories are refused. No CPU or MPS training fallback exists.

After provisioning and admitting the Linux environment, transfer the fixture
and run exactly once with an explicit physical GPU index or full GPU UUID:

```bash
"$PYTHON" -I scripts/accept_standalone_sft.py run "$TRANSFERRED_FIXTURE_DIRECTORY" --gpu 0
```

The script refuses source/editable Core/Hebe origins, installed Diana/Apollo,
non-Linux execution, an implicit/multiple GPU selection, changed data/configuration
bytes or model layout,
existing checkpoint output and repeat attempts. It launches one owned
`torch.distributed.run --standalone --nproc-per-node=1 --run-path --start-method=spawn`
child. The callable worker must retain its coordinator's process group; the
script refuses a detached worker before provider/device admission. That child calls
the public service entry, preserving its provenance guard before trainer/device
setup. The declared job is two steps over two epochs (four rows, batch four,
micro-batch two), seed 23, learning rate 0.001, length 64, and resume disabled.
The child has a 600-second wall-clock limit, followed by bounded group cleanup;
there is no retry or hidden resume after failure.
The parent, actual trainer worker and fresh reload worker each verify installed
wheel archive hashes and every hashed RECORD member. The workers remove inherited
Python path/home overrides and disable user site packages. Linux `waitid` observes
the owned leader without reaping it, allowing Core's group cleanup to run on
normal, failed and timed-out exits before the final wait.

Successful S10 acceptance requires all of the following in `run-report.json`:

- The child succeeded and its owned process group is gone.
- `checkpoints/global_step_2/huggingface` contains the full saved tiny model.
- Actual saved tensors changed beyond FP32/BF16/FP16 conversion alone.
- A separate, local-only CPU consumer process reloads the model/tokenizer and
  agrees with the saved tensors and
  produces finite logits; the original prepared inputs and provider/runtime
  identities remain unchanged.

Retain `prepared.json`, `profile.json`, `training-config.yaml`, `train.parquet`,
the initial model, `run-attempt.json`, `training.log`, `run-report.json`, complete
step-2 checkpoint, `trainer-provider.json`, `reload.log`, `reload-report.json`,
combination verification and ordinary environment inventory.
Preparation and constructed oracle tests on Mac do not satisfy these S10
requirements. Training loss improvement or task quality is not claimed by this
small changed-weights/reload acceptance profile.
