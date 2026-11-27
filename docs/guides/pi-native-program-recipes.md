> Historical example commands: the Python/YAML example runners in this guide are retired. Use the [current shell launcher guide](quickstart.md) for new runs; historical commands require the [original source](https://example.invalid/private-reference).

# Pi-generated programs with native execution through a YAML recipe

```sh
python -m alphahebe.workflows.fixed experiment.yaml --validate
python -m alphahebe.workflows.fixed experiment.yaml
```

Start from `tests/fixtures/legacy_examples/workflows/fixed/pi-native-program.yaml`.
`task.adapter: pi-native-program` selects a Pi target that generates Python programs for native
isolated execution and original-verifier scoring. The current benchmark binding
uses prepared EvoX catalog entries; it is not an arbitrary harness adapter.
`--validate` compiles the public
recipe without loading task adapters, data, credentials or models. Execution also
validates original assets, dependencies, sandbox and effective target binding
before optimizer calls. Compilation is not an experiment result.

This example uses a configuration candidate. For actual editable Pi application
source, use `candidate.kind: source` and
[`pi-source-program.yaml`](../../tests/fixtures/legacy_examples/workflows/fixed/pi-source-program.yaml); see
[source execution, authority and recovery](pi-source-program-recipes.md).
Both forms use this same task adapter and original verifier, not a method-specific
execution path.

The example requests `thinking_level: medium` for both optimizer and target.
This is a setting for new runs, not a reinterpretation of historical runs that
used `off`. Changing either role's thinking level changes experiment identity.
The earlier proposed `evox-native` adapter name and module path are replaced,
without an alias; use a new run ID/output, and the original frozen source for
old-run resume. The `evox-native` dependency extra and `evox_native` benchmark/scorer
names still describe the existing dependency/data contracts, not the adapter selector.

This adapter requires the pinned Diana/Pi runtime, an enforced platform isolation
backend, and the `diana,evox-native` extras plus the chosen search backend and
task's scientific dependencies. It neither starts a VM nor installs missing assets.
The same Python/YAML entry supports macOS Seatbelt and Linux bubblewrap + seccomp.
See the [Linux validation and prerequisites](../validation/pi-linux-source-validation.md) for the
tested x86_64 setup and limitations; Windows is unsupported.

## First-time setup

Use the [approved independent-wheel installation](installation.md) with
`cli`, `diana` and `evox-native` in the Python 3.12 execution profile. Provision
its ordinary scientific dependencies separately and verify the approved Alpha
artifacts in that same environment. Diana is installed as a package and must
match Hebe's reviewed pin and anchor; no Diana source submodule is needed.

Install Node.js >=22.19 and pnpm before preparing the Pi SDK. Neither a global Pi
installation nor another user's runtime cache is required. For either a wheel or
an editable install, copy the **packaged** manifests into your own writable runtime:

```sh
python - <<'PY'
from importlib.resources import files
from pathlib import Path
runtime = Path.home() / ".local/share/alphahebe/pi-runtime"
runtime.mkdir(parents=True, exist_ok=False)
package = files("alphahebe.integrations.pi")
for name in ("package.json", "pnpm-lock.yaml"):
    (runtime / name).write_bytes(package.joinpath(name).read_bytes())
print(runtime)
PY
pnpm --dir "$HOME/.local/share/alphahebe/pi-runtime" install --frozen-lockfile --ignore-scripts
```

This explicitly installs the pinned dependencies **before** the experiment. Trials
never install packages. The directory above is only a conventional default:
`models.optimizer.sdk_path` and `models.target.options.sdk_path` may point to any
matching dedicated runtime. Both public recipes declare the Node executable, SDK
directory and auth reference for **both** roles. `node: node` resolves through your
PATH; replace it with your own executable path when necessary. `~` expands to the
invoking user's home and relative configuration paths belong to the YAML directory.
Python provides the entry point and evaluator orchestration; it does not replace
Node, which executes Pi and the harness's JS/MJS application modules.

Use your own authorized Codex sign-in and set both `codex_auth_file` references to
its auth file. The exact requested model must be available to your account;
passing configuration validation is not proof of entitlement. Tokens never belong
in YAML. If your network needs a proxy, add the same explicit credential-free
`http_proxy: http://localhost:PORT` to `models.optimizer` and
`models.target.options`; shell proxy variables are intentionally not inherited.

macOS requires Seatbelt. Linux requires `bwrap`, a C compiler named `cc`, runtime
`libseccomp.so.2` and permitted user/mount/PID/network namespaces. The packaged
trusted guard is compiled during setup; development headers are not required.
Both the Pi source worker and generated Python program pass kernel-boundary
witnesses before candidate code executes. There is no VM, Docker or unisolated
fallback. Missing tools or disallowed namespaces fail explicitly.
The selected Node and Python installations must fit the isolated runtime,
site-packages and system-library boundaries. Standalone macOS runtime layouts
have been exercised; Homebrew layouts with external formula dylibs have not been
validated here and may fail preflight. Do not broaden HOME or host filesystem
access to get around a failed sandbox check.

## Prepare original Circle Packing assets

The repository does not contain a ready-made catalog or another user's benchmark
overlay. Obtain a clean SkyDiscover checkout yourself, record its exact revision,
and prepare the original square Circle Packing task. From the AlphaHebe checkout:

```sh
git clone https://github.com/skydiscover-ai/skydiscover.git ../skydiscover
REVISION=$(git -C ../skydiscover rev-parse HEAD)
git -C ../skydiscover checkout --detach "$REVISION"
python examples/integrations/prepare_evox_native.py \
  --repository ../skydiscover \
  --revision "$REVISION" \
  --task circle_packing_square \
  --output benchmark-assets/evox/catalog.json
```

The explicit clone is the user's asset-download step; the preparation CLI itself
does not download, contact a model, execute the seed/verifier or edit the checkout.
It checks clean exact-Git provenance, supported function interfaces, original
prompt/config, dependency declarations and complete bounded task-tree hashes.
It refuses an existing output and writes only the new catalog. Search and
independent promotion use the same unchanged original objective; no held-out split
is invented. The upstream config's LLM/search settings are provenance, not overrides
of the model and budgets in your AlphaHebe YAML.

`--revision` is required to bind the caller's exact clean checkout, not to require
a fixed upstream release. The published validation used
`0d932b690670a7e544388ad362e9876c8bd256a0`. To reproduce it, explicitly check out
that commit before assigning `REVISION`; otherwise choose your own clean revision.
Every revision must satisfy the same original task interfaces, dependency
declarations and complete asset hashes. If upstream changes those contracts,
preparation fails rather than silently adapting or weakening the verifier.

The helper currently prepares **only** `circle_packing_square`; other benchmark
catalogs still require deliberate full asset/mode bindings. Paths in the generated
catalog are relative to its own directory. Move the checkout and catalog together
while preserving their relative layout, or prepare a new catalog for another layout.
Do not reuse a completed run identity after changing resolved assets or paths.

## Settings and actual consumers

| Setting | YAML owner | Consumer |
| --- | --- | --- |
| Benchmark | `task.options.catalog`, `benchmark` | Prepared original task and mode bindings |
| Optimizer model | `models.optimizer` | Pi optimizer sessions |
| Target model | `models.target` (`backend: pi`) | Every target stage; binding checked |
| Initial harness | `candidate.options.agent` mapping or file | Validated baseline CAS version |
| Mutable fields | `candidate.options.mutable_paths` | Bounded materializer |
| Iterations/trial/tool budgets | `search.iterations`, `max_trials`, `max_tool_calls` | Existing controller |
| Method/features | `search.method` or explicit `strategies` | Existing unified search compiler |
| Search seed | `run.seed` | Search/batch sampling, not model/verifier RNG |
| Repeated target samples | `execution.repeats` | Diana `num_samples`, averaged evidence |
| Task retries | `execution.options.task_retries` | Diana task lifecycle |
| Candidate limits | `execution.options.native` | Native sandbox/RPC |
| Evaluation/trial timeout | `execution.timeout_seconds` | Diana envelope and search trial |
| Thinking/request/session limits | Pi model role options | Actual model sessions |
| Independent acceptance | `acceptance.promotion` | Protected comparison |
| Output/resume | `run.output`, `run.resume` | Exclusive ownership/history/journals |

Choose any prepared catalog benchmark ID; there is no fixed fourteen-job queue.
Optimizer and target models may differ. A model must be registered in the
selected Pi backend and available to the account; a YAML name is not evidence
of provider entitlement. Change the configuration and use a new run ID/output
for a new scientific setting, rather than mutating a completed run.

The initial harness has one to three stages. Only `system_prompt`, `stages` and
`submit_description` are mutable; model, credentials, permissions, verifier and
private data are not candidate fields. Native target options must declare
`isolate_process_group: false` and `require_tool_call: true`. Contradictions fail
instead of being silently overridden.

## Explicit capability limits

- Original-verifier composition requires `workers: 1`, `max_concurrent: 1`.
  Other values are rejected, not accepted as unimplemented parallelism.
- Increase the evaluation deadline for repeats: it must exceed
  `repeats * (3 * target.timeout_seconds + native.timeout_seconds + 30)`.
  More time does not grant extra search iterations or alter the original score.
  This is a total evaluation deadline: configured task retries share it rather
  than resetting the wall-clock budget.
- Candidate numeric threads remain one and JAX is CPU-only. RSS/scratch/host-floor
  limits are reactive, not Linux cgroups or hard CPU-core quotas.
- Custom OpenAI-compatible Completions/Responses endpoints support declared
  `temperature`, `top_p`, `generation_seed`; these reach the actual payload and
  enter identity. Builtin Codex and unsupported APIs reject those explicit
  overrides. Builtin `max_tokens`/`context_window` overrides remain unsupported.
  For a target, put these Pi fields in `models.target.options`.
- Catalog `case_counts_and_rng`, `official_config_values` and similar fields are
  provenance, not knobs that alter original verifier cases/RNG. New data require
  new checksummed assets and bindings, not editing a seed description.

## Assets, protected evaluation and recovery

Use a prepared JSON catalog with `schema_version: 1` and unique task IDs. It pins
the original clean Git revision, public prompt, seed source, verifier tree,
public helpers and complete data hashes. This consumes the same prepared-catalog
schema as the recorded native experiments; it does not download or silently shrink tasks.
Recipe paths belong to the YAML directory; catalog asset paths may be absolute
or relative to its directory. External initial-agent files are loaded and bound
to baseline material, so a content change refuses resume.

ARC's `final_held_out` binding automatically requires a protected audit of the
actual retained/promoted version after selection. Its answers and scores never
become search feedback. A contradictory `acceptance.options.final_audit` fails.
Math/ADRS independently reexecute their original objective; no hidden split is
invented. A failed candidate may be rejected while retaining a measured baseline;
failed incumbents or different evaluator identities cannot form valid promotion.

`selected/manifest.json` and `payload.bin` match the final canonical CAS version;
`selected.json` shows that same artifact, not a rejected search candidate.
To start another configuration search from a previous selected harness, point
`candidate.options.agent` at its UTF-8 `selected/payload.bin` export and use a
new run ID/output. This is an explicit new baseline, not a resume with changed
scientific settings.
Search winner fields remain separate. Explicit resume requires the same recipe,
assets, models, runtime and receipts, and does not redispatch completed audits
or evaluations. Uncertain effects require reconciliation; failures are not
rewritten as zero scores. Credential values are never copied into recipes.

The old one-round example and archived experiments retain their frozen contracts.
New experiments use this entry; do not restart the completed campaign to change
a setting.

See the [portability validation report](../validation/pi-native-portability-validation.md) for
relocated installation tests and the retained historical timeout, and the
[subsequent stream/run validation](../validation/pi-codex-stream-validation.md) for the repair
and completed no-total-time source RSI. Compilation or model connectivity alone
is not a completed RSI result.
