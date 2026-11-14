# Bounded native Meta-Harness smoke

`configs/baseline/smoke_meta_harness.yaml` runs the existing Meta-Harness source
optimizer through the public baseline command. The target is the actual Pi
process harness; the proposer and target use an existing local model endpoint.
The source artifact is a single Pi extension, not a replacement solver or mocked
model response. Public and held-out arithmetic tasks have separate identities.
This checks integration and accounting, not benchmark effectiveness.

Prepare a standalone clean Git workspace with exactly one tracked source file:

```sh
META_WORKSPACE=$(mktemp -d)
cp examples/text_opt_methods/meta_native.ts "$META_WORKSPACE/solver.ts"
git -C "$META_WORKSPACE" init
git -C "$META_WORKSPACE" add solver.ts
git -C "$META_WORKSPACE" commit -m 'Freeze native Meta-Harness smoke source'
META_PROCESS_ROOT=$(mktemp -d)
chmod 700 "$META_PROCESS_ROOT"
```

Set the template's `artifact.source.workspace` to that workspace and set
`target.config.pi_bin` and `target.config.process_root` to the installed executable
and private directory. Keep the actual Node executable on `PATH`. Configure the
existing target/proposer model endpoints and use `OPENAI_API_KEY` as an environment
reference. Do not put credentials in YAML. The template uses Qwen3.8-27B-FP8 on
localhost as the verified deployment example; other endpoints need qualification.

```sh
python scripts/run_baseline.py validate \
  --config configs/baseline/smoke_meta_harness.yaml --output /new/validation-dir
python scripts/run_baseline.py run \
  --config configs/baseline/smoke_meta_harness.yaml --output /new/meta-run
python scripts/run_baseline.py run \
  --config configs/baseline/smoke_meta_harness.yaml --output /new/meta-run --resume
```

Validation checks the source workspace, declared configuration and native host
capability without model work. Native Mac execution requires Diana's qualified
ownership capability and direct installed binaries rather than Apple developer
shims. Retain the clean source workspace and identical settings for CLI resume.

The frozen run has one optimizer iteration. Each target episode permits 256
output tokens, three turns and 60 seconds. One proposer session permits 2048
output tokens per response, at most two protocol attempts within 60 seconds, and
45 seconds per HTTP request. Outer reservations allow two search samples, two
promotion samples, one proposer session and 300 seconds. No model or tool call
inside a target episode is falsely counted as a complete target measurement.

Inspect `native/private/proposer/iteration-000001` for the real proposal, syntax
checks and physical request count. Diana result metadata records the loaded
source-tree digest; compare it with baseline and proposed source bytes. The
candidate trajectory should substantiate any claimed behavioral change. An
unchanged winner can legitimately receive one held-out measurement and retain
its incumbent: no improvement is required or implied by this smoke.

Also verify that held-out task details are absent from the proposer request,
completed replay leaves journals and budget reservations unchanged, the source
workspace remains clean, and no native invocation leases remain. A malformed,
truncated or timed-out proposal is a failed attempt, not a valid measured zero.
Linux, NVIDIA, other target backends and scientific improvement are outside this
Mac verification profile.
