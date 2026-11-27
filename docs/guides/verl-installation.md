# Install the external verl training engine

Hebe uses unmodified official verl v0.9.1 commit
`1876b06d0a3e4e71e06230be10af14492ca8a75b` for native training. The same commit
is recorded in `alphahebe/backends/verl/pin.json`. Hebe's source tree has no
verl submodule. Artifact/history APIs, text optimization and Diana evaluation
do not need this optional training engine.

Use the isolated Python/CUDA environment selected by the
[training profile](baselines.md). Install its declared native dependencies and
the approved Hebe and Diana wheels through the
[package installation procedure](../../INSTALL.md). A source checkout alone
does not supply Torch, CUDA, FlashAttention, Ray or the selected rollout engine.

## Fetch the pinned source

Choose a new absolute path outside the Hebe checkout. Keep this Git checkout
for the lifetime of the trainer environment; the runtime verifies its actual
import origin, commit and clean working tree before training.

```bash
hebe_verl_source=/absolute/external/verl
hebe_verl_commit=1876b06d0a3e4e71e06230be10af14492ca8a75b

git clone --filter=blob:none --no-checkout \
  https://github.com/verl-project/verl.git "$hebe_verl_source"
git -C "$hebe_verl_source" checkout --detach "$hebe_verl_commit"
test "$(git -C "$hebe_verl_source" remote get-url origin)" = \
  https://github.com/verl-project/verl.git
test "$(git -C "$hebe_verl_source" rev-parse HEAD)" = "$hebe_verl_commit"
test -z "$(git -C "$hebe_verl_source" status --porcelain --untracked-files=all)"
```

## Install and verify the imported checkout

In that isolated trainer environment, install the selected compatible native
dependencies, then bind this checkout with path-based editable mode:

```bash
python -m pip install --config-settings editable_mode=compat -e "$hebe_verl_source"
python -m pip check
python -I - <<'PY'
from alphahebe.backends.verl.runtime.provenance import verify_runtime

runtime = verify_runtime()
print(runtime["origins"]["verl"])
print(runtime["commits"]["verl"])
PY
```

The printed path must be the selected external checkout and the printed commit
must be `1876b06d0a3e4e71e06230be10af14492ca8a75b`. Run the provenance check
outside the source directories as well. Keep the checkout clean after
installation; tracked changes and untracked files are both rejected.

Retain `.git` metadata. A copied package directory or an ordinary wheel/Git-URL
wheel installation does not satisfy the clean-checkout contract. Do not replace
the pin with a floating branch, patch the engine or bypass provenance to make an
environment pass. The trainer's native import/ABI preflight remains a separate
admission check before sampling. These setup commands do not launch training or
establish GPU execution or numerical parity.
