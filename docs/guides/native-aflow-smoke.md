> Historical example commands: the Python/YAML example runners in this guide are retired. Use the [current shell launcher guide](quickstart.md) for new runs; historical commands require the [original source](https://example.invalid/private-reference).

# Bounded native AFlow smoke

`tests/fixtures/legacy_examples/method_templates/smoke_aflow.yaml` runs the pinned official AFlow controller
through the same public baseline command as the other methods. It proposes a
serialized Diana configuration, permits only `config.system_prompt` to change,
and evaluates the actual Pi target. It does not claim arbitrary workflow graph
editing or optimization effectiveness.

Use the approved independent Hebe/Core/Diana wheels, the local OpenAI-compatible
model service, a real Pi executable and an owned 0700 process directory. The
AFlow source must be the trusted `FoundationAgents/AFlow` revision
`3f457218fc716093fe53f6df8a5d5e6379d66346` (source digest
`bf95dcefdd443de53313b7a13986d330a9647cbc22333853b7f183ad37d57009`). Set `PI_BIN`,
`PROCESS_ROOT`, and `AFLOW_ROOT` to those already prepared paths. Supply credentials
through `OPENAI_API_KEY`; no credential belongs in the YAML.

```sh
export LITELLM_LOCAL_MODEL_COST_MAP=True
python scripts/run_baseline.py validate \
  --config tests/fixtures/legacy_examples/method_templates/smoke_aflow.yaml --output aflow-plan \
  --set "target.config.pi_bin=$PI_BIN" \
  --set "target.config.process_root=$PROCESS_ROOT" \
  --set "optimizer.root=$AFLOW_ROOT"
python scripts/run_baseline.py run \
  --config tests/fixtures/legacy_examples/method_templates/smoke_aflow.yaml --output aflow-run \
  --set "target.config.pi_bin=$PI_BIN" \
  --set "target.config.process_root=$PROCESS_ROOT" \
  --set "optimizer.root=$AFLOW_ROOT"
```

The frozen protocol has one AFlow round, one validation sample per artifact,
separate public (`11 + 12`) and held-out (`20 + 3`) tasks and the unchanged exact
match scorer. The outer cap is two search attempts, two promotion attempts,
two reflection calls and 300 seconds. The target uses 256 output tokens, three
turns and 60 seconds; reflection uses 2048 output tokens, reasoning effort `none`
and 45 seconds. A cap is not a claim of actual consumption: an unchanged winner
needs only one independent promotion measurement.

Inspect `native/summary.json`, the durable call journals, measured execution
records and allowlisted artifact digests. A candidate must actually reach Pi;
merely producing JSON does not complete this check. Keep failed and truncated
runs as failures and use a new identity for any protocol change.

The same run command with `--resume` supports completed replay. AFlow rebuilds
its native working files in a separate replay directory; existing journals,
reservations, results and execution counts must stay unchanged, with no new model
requests. This is different from requiring the entire working directory to have
no new files. TextGrad/SkillOpt do not support this replay route.

This is a bounded engineering check on the qualified Mac native runtime. Linux,
NVIDIA and container execution are outside this validation profile.

## November 14, 2026 witness

The [portable result](../validation/aflow-native-macos-witness.json) records the
actual installed Hebe `e0d4683` wheel and Diana `f596cae` provider. One official
AFlow proposal produced a different allowlisted prompt, which the real Pi target
loaded. Two search measurements and one independent promotion measurement all
scored 1.0; the controller retained the baseline (`no_change`). One reflection
request was reserved. This does not demonstrate an optimization benefit.

Completed replay preserved every existing evidence file and execution count;
only the native replay working copy was added. Protected problem text was absent
from the method journal, and no native process leases remained. The initial run
under the previous approved provider is retained separately in local validation
storage; its protocol was unchanged for this provider-pin repeat.
