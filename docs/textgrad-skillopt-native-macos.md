# TextGrad and SkillOpt native Mac closed-loop witnesses

These are bounded engineering checks for #81, not frozen-problem effectiveness
experiments for #80. Both methods run through the unchanged public
`scripts/run_baseline.py` entry point, use the actual native Pi target, consume its
real answer/score, execute the original method's prompt update procedure,
and retain controller-owned independent evaluation.

## Frozen execution identities

The initial runs used Hebe package source `1c73710271610a50240973e2fc41ac4633e94a97`
(in merged main `39ea240073773b381418d67daa236bbfb36ea38c`) and the independently
installed wheel SHA256
`074d855a827612e0786444e43813b1f122d302bb661e53c924390ae14054f42c`.
Diana was pinned to `f0cc62b66cdb4ef73be6cfebfabff01a7c5f7738`, with Core 0.1.2.
After the strict OpenCode provider merge, both methods were repeated with the
same frozen configurations and fresh output directories using Hebe
`e0d4683573690fdfc8da80741c7b1ec3e13f37cd`, wheel SHA256
`b3955b4d2a3126a4a19d6aa74023e76aed46b1bd4972b118778b9f42c8b556e6`,
and Diana `f596cae192a86dcc288c785a6df2ddbf589e23d4`. Each witness retains its
actual execution identity; later release changes do not retroactively change it.

The actual method dependencies were TextGrad 0.1.8 and SkillOpt 0.2.0 at
`e4ea6a6771e797ef820cdd8bfea64c57e0481065`.

Host: Apple Silicon macOS 27.2.1, Python 3.13.18, Node 24.22.3, Pi 0.85.1.
The existing local service supplied `qwen3.8-27b-fp8`; its model weight revision
was not independently re-frozen for these runs. `LITELLM_LOCAL_MODEL_COST_MAP=True`
kept optional dependency initialization from fetching a remote pricing map.
Linux, NVIDIA, containers and paid model endpoints were not exercised.

## Protocol and results

Each method had one update step and one public arithmetic problem (`11 + 12`),
with a separate protected problem (`20 + 3`) for the promotion controller. Diana's
unchanged exact-match scorer owned the answers. Both configurations used 6 search
attempts, 2 promotion attempts, 4 reflection calls and a 300-second outer deadline.
The target retained 256 output tokens, three turns and a 60-second timeout;
reflection used 2048 tokens, reasoning effort `none`, and a 45-second request cap.
The method deadline was 240 seconds. There were no retries or protocol revisions.

| Run | Search samples | Reflection requests | Independent promotion samples | Outcome |
| --- | ---: | ---: | ---: | --- |
| Initial TextGrad | 4 | 3 | 2 | Changed candidate passed native method admission; controller retained incumbent on tie |
| Initial SkillOpt | 4 | 1 | 1 | Changed candidate tied and was rejected by native ReflACT; controller evaluated unchanged winner |
| Provider-pin TextGrad | 4 | 3 | 1 | Update procedure returned unchanged prompt; controller evaluated unchanged winner |
| Provider-pin SkillOpt | 4 | 1 | 1 | Changed candidate tied and was rejected by native ReflACT; controller evaluated unchanged winner |

All 21 target records completed and scored 1.0. The initial runs and the
provider-pin SkillOpt repeat each contain two distinct prompt digests linked to
completed executions, proving the modified prompt reached the target. The
provider-pin TextGrad repeat contains only one prompt digest: its real
forward/backward/TGD procedure completed but produced a null update. This repeat
does not independently demonstrate a changed candidate; the initial TextGrad
witness retains that evidence under its original identity. No extra stochastic
replications were run to obtain a desired outcome.

TextGrad used its actual forward/backward/TGD graph; SkillOpt used the official
ReflACT trainer with one completed update step. Reflection journals exclude the
protected problem. No process leases remained. Unsupported `--resume` was
rejected with exit code 2 before work for both routes, including the provider-pin
repeats; their run bytes remained unchanged. None of these results is a measured
improvement.

The outer ledger includes one bridge baseline observation in addition to the
method's three task/verifier calls. Reflection counts agree with physical
transport attempts. Nested Pi model/tool calls are not relabelled as outer
measurement units, and unknown physical task-attempt accounting is not reported
as measured zero.

Portable raw-result summaries are recorded in the
initial [TextGrad witness](validation/textgrad-native-macos-witness.json) and
[SkillOpt witness](validation/skillopt-native-macos-witness.json), and the
provider-pin [TextGrad witness](validation/textgrad-provider-pin-witness.json) and
[SkillOpt witness](validation/skillopt-provider-pin-witness.json). The local run
manifests, requested/resolved configurations, immutable reports, journals and
private evaluation records are retained in the task's Mac validation storage.

## Reproduce

Use `configs/baseline/smoke_textgrad.yaml` or
`configs/baseline/smoke_skillopt.yaml`. Materialize the Pi executable and an owned
private directory with mode 0700, and select the local endpoint/model if needed.
For example, with those prerequisite paths already set:

```sh
export LITELLM_LOCAL_MODEL_COST_MAP=True
python scripts/run_baseline.py validate \
  --config configs/baseline/smoke_textgrad.yaml --output textgrad-plan \
  --set "target.config.pi_bin=$PI_BIN" \
  --set "target.config.process_root=$PROCESS_ROOT"
python scripts/run_baseline.py run \
  --config configs/baseline/smoke_textgrad.yaml --output textgrad-run \
  --set "target.config.pi_bin=$PI_BIN" \
  --set "target.config.process_root=$PROCESS_ROOT"
```

Provide `OPENAI_API_KEY` through the environment if the service requires it. The
native Mac capability probe must be allowed by the host; a nested or restricted
sandbox is rejected before model execution. The templates are deployment
examples, not a claim that arbitrary host installations are qualified.
