# Native macOS EvoX harness optimization

`examples/pi_evox_native.py` composes the existing Pi harness optimizer, Diana
execution, canonical history, ordered GEPA controller, and independent promotion
for one frozen benchmark task. It requires no Linux VM or Docker daemon.

This path is a compatibility experiment, not a reproduction of the EvoX paper's
full search budgets, evaluation hardware, or scores. The separately supplied task
catalog must pin a clean upstream Git revision, complete original cases, seed,
evaluator assets, explicitly public helper modules, data files, prompts and their
digests. Missing data or incompatible declared dependencies must be repaired
before contacting the optimizer model; do not silently reduce a benchmark.

New users should start with the [portable YAML setup guide](pi-native-program-recipes.md#first-time-setup).
It installs a user-owned pinned Pi runtime and prepares the original Circle Packing
catalog directly from a caller-provided clean SkyDiscover checkout using
`examples/prepare_evox_native.py`. That helper needs no model credential, performs
no downloads or evaluation, and does not rely on historical experiment overlays.
Other benchmark types still require their own complete original asset bindings.
The native path requires macOS Seatbelt and a compatible isolated Node/Python
runtime; it is not a promise that arbitrary Homebrew dylib layouts or other
operating systems work without validation.

## Ownership

| Module | Responsibility |
| --- | --- |
| `alphadiana.engine.native_runtime` | Candidate-only Seatbelt process, bounded JSON RPC, deadlines, resource guards and cleanup. |
| `alphadiana.engine.native_runtime._worker` | Untrusted process entrypoint; imports candidate code and returns data, never scores. |
| `alphadiana.benchmarks.evox._codec` | Fixed data-only array/tensor/table/graph and reference codecs; no pickle or arbitrary constructors. |
| `alphadiana.benchmarks.evox` | Frozen task bindings and unchanged official verifier logic, with candidate imports redirected to RPC. |
| `pi_target.py` | Fixed model/auth binding and bounded target trace; only declarative harness fields are mutable. |
| `examples/pi_evox_native.py` | One real RSI round, durable CAS/journals, independent promotion and selected export. |

The candidate cannot read model credentials, private evaluator assets or ARC test
answers, and cannot modify the original verifier process. Candidate arguments are
call-by-value snapshots. Returned arrays/tensors/tables/topologies carry results;
in-place mutation does not modify verifier-owned inputs. PRISM placement references
resolve to the original, unchanged input Models. This intentionally does not
preserve unsafe shared-object mutation across the verifier boundary.

Resource identities state the actual enforcement: Seatbelt filesystem/network/
fork restrictions, per-file `RLIMIT_FSIZE`, bounded RPC, and reactive RSS, scratch
and host-free-memory/disk guards. Thread environment settings are not a hard
CPU-core allocation; reactive guards are not kernel memory or aggregate-disk
quotas. Before candidate import, a bootstrap handshake binds its PID and creation
time in a private controller registry. On an outer deadline Diana stops its
worker group and also reaps exact registered candidates, including programs
that changed their own process group. Long queues still need a host supervisor.

## Invocation

Install `alphahebe[diana,evox-native,gepa]` and each chosen task's declared
scientific dependencies in an isolated Python environment. Use the pinned Pi
SDK and an explicit Node executable. A prepared catalog is evaluator-owned, not
an optimizer-provided configuration.

```sh
python examples/pi_evox_native.py \
  --catalog /absolute/path/catalog.json \
  --task circle_packing_square \
  --native-config /absolute/path/native-config.json \
  --optimizer-config /absolute/path/optimizer-config.json \
  --target-config /absolute/path/target-config.json \
  --output /absolute/path/new-run-directory
```

Model configurations use `PiOptimizerConfig` fields. For Codex authentication,
specify `provider: openai-codex`, the exact requested model, and an absolute
`codex_auth_file` path. Never put tokens in configuration or portable artifacts.
The target is fixed to the evaluator-owned `submit_answer` tool; no ambient Pi
shell, filesystem, extension or project discovery is enabled.

There is exactly one ordered controller-owned reflection/mutation/evaluation
round. Valid zero scores, retained baselines and no improvement remain valid
outcomes; machinery failures or missing evaluations do not become successful
zero-score experiments. Completed calls are journaled, version bytes live in the
canonical CAS, and existing exports are checked against selected CAS bytes on
explicit `--resume`. Unresolved dispatches require reconciliation, not fresh
unrecorded replay.

Math and ADRS use fresh same-objective promotion reexecution, not an invented
held-out split. ARC optimization and promotion use only public training pairs;
after selection, a separate original post-discovery verifier audits private test
labels without feeding them back into search. Runtime-sensitive ADRS scores
include RPC/platform overhead and are not paper-hardware comparisons.
