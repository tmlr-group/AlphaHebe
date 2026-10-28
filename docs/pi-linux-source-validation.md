# Linux source-level RSI validation

Validated on Linux x86_64 on 2026-10-28 using the same
[`python -m alphahebe.pipeline`](pi-source-program-recipes.md) entry and source
recipe as macOS. This is an engineering acceptance check, not a packing-quality
improvement or a claim that every Linux distribution is supported.

## Prerequisites and isolation

- Python 3.12 in the selected Conda environment; scientific dependencies installed
  before dispatch. The explicit Conda runtime/scientific-import check passed.
- Node.js >=22.19 and the fixed Pi 0.85.1 runtime, independently configured for
  optimizer and target. The tested Node version was 26.3.0.
- `bwrap` on PATH (tested 0.6.1), `cc`, runtime `libseccomp.so.2` (tested 2.5.3),
  and a host that permits user, mount, PID and network namespaces. Development
  seccomp headers are not required; the packaged trusted guard uses the runtime ABI.
- The caller's authorized Codex auth-file reference and, where necessary, an
  explicit credential-free proxy in **both** model roles. Tokens stay outside YAML
  and candidate workspaces. Shell proxy variables are not inherited.

No Docker/Podman daemon, OCI image, VM or GPU was used. Python remains the CLI and
evaluation controller; Pi and the editable JS/MJS application still require Node.
The backend is selected from the host platform, not a new recipe-specific method.

Bubblewrap exposes an empty-root namespace with only read-only runtime, source,
bootstrap and system-library grants, plus one private writable scratch directory.
The trusted preload constructor installs a default-deny seccomp filter before
interpreter startup. Threads work; subprocesses, subsequent exec, sockets and
namespace/cross-process authority are denied. The credential-owning model broker
and original verifier remain outside the candidate process.

Every Python and source worker witnesses actual kernel denials before loading
candidate code; an ignored loader guard fails closed. The guard has a fixed
namespace-local path so whitespace in the host temporary directory cannot disable
`LD_PRELOAD`. Binary, launcher, constructor and kernel identities are bound into
execution evidence. No unisolated fallback is available when prerequisites fail.

macOS continues to use Seatbelt. Windows is unsupported. Linux aarch64 is
recognized by the guard but was **not** executed in this validation. Other Node,
Python, libc and Linux policy combinations must pass their own preflight.

## Real experiment

| Setting | Recorded value |
| --- | --- |
| Optimizer and target | Codex sign-in, `gpt-6-luna`, `medium` |
| Candidate | Source; five baseline modules; only those JS/MJS files mutable |
| Search | Meta-Harness; 1 iteration; at most 6 trials / 96 optimizer tool calls |
| Optimizer / launcher total deadline | None |
| Individual request / harness / evaluation / native limits | 180 / 240 / 600 / 60 seconds |
| Target budgets | 8 model calls / 32 tool-call blocks |
| Source / native RSS limits | 1024 / 2048 MiB, reactive accounting |
| Source / native scratch limits | 64 / 128 MiB, reactive accounting |
| Upstream assets | Clean SkyDiscover `0d932b690670a7e544388ad362e9876c8bd256a0` |
| Original verifier SHA256 | `672e8f36b18855d721ae3d7adc53883bb97050f2174b95793d306c1c8fbdd6f9` |
| Pinned Diana | `3bdbb66297aae036badfc2c3e272402d2ba6984b` |
| Installed Hebe wheel SHA256 | `584b36f677b85bb9036e8ab2dea427040d69fa953b7345dcc78b1a2f499ac435` |
| Hebe implementation digest | `edff066541400a08fed56b5de223c33203fac51e5f4e50eff87b769fc1f6c91f` |

These are the measured run's settings, not byte-identical public sample defaults.
The public source recipe allows 600 seconds per native call, 1800 per evaluation
and 4096 MiB native RSS; this check used the tighter values above. All remain
individual-operation limits, not a total optimizer-session deadline.

The existing server runtime and assets were reused without dependency/model
downloads. A systemd user service owned the process, with no automatic retries or
whole-run timeout. Its PID/creation identity and survival were observed after the
initiating SSH call ended. The owner additionally enforced an 8 GiB service
memory ceiling, a 6 GiB process-tree RSS watchdog, and host free-memory/disk floors.
These acceptance-owner controls are not implied by the plain foreground CLI.

The run completed in **343.391 seconds**, with 21 finalized optimizer responses,
20 optimizer tool results, **5 search executions + 2 independent protected
executions**, and exit code 0. All seven execution records were complete and
`valid_scored`; the unchanged original verifier's hash was checked for each.
Zero or invalid golden-verifier outcomes were preserved as such, not substituted
for provider, sandbox or execution failures.

The original verifier gave the first baseline a valid zero score; later generated
solutions included invalid programs. One genuinely changed `workflow.mjs` executed
an extra user review turn, visible in the broker trace, and two changed workflow
versions were executed. All five source-file hashes, executed-source identity,
canonical CAS payloads and exported selection matched the retained versions.

Search selected the baseline. Independent acceptance then reran that selected
baseline on both sides; scores were approximately **0.9826243** and **0**, with
the latter preserving an original generated-program `ValueError`. The result was
correctly `no_change` / retained baseline, not a claimed optimization gain or an
independent comparison against the rejected changed-source candidate.

## Recovery and rollback

On the sealed real run, explicit resume was invoked with optimizer requests and
Diana dispatch forbidden. It returned the original result with **zero new calls**;
all original result, receipt, CAS, export and database bytes remained unchanged
(7 artifact versions, 7 executions, 1 promotion decision).

In a **separate copied repository**, an actually executed changed-source version
was materialized and switched back to the retained baseline. The check compared
the five MJS files, not merely version-marker differences:

- Changed workflow SHA256: `7e8dbe83e49f4961bbabd5fd20568d5b5f6295bdcb1fd01ca5026ba85db6e4a7`.
- Restored baseline workflow SHA256: `6de1d46aa3c3f9ced946e9f2e294edd9bcb5e40d06972d9666d645387d9e50bd`.
- Every baseline source byte was restored; the changed-source backup survived.
- Repeating the completed restore returned its original receipt without a new
  lifecycle event. Original experiment/promotion evidence stayed unchanged.

Manual restoration is not scientific promotion. The initial equal-content
version-pointer rehearsal did not prove changed-source rollback; the distinct
source-byte check above was performed separately rather than counting a changed
version marker as a changed program.

## Software validation and limitations

These software checks use constructed local provider responses unless explicitly
identified as the real experiment above:

| Check | Observed result |
| --- | --- |
| Linux native Python + kernel boundaries, including explicit Conda Python | 44 passed |
| Linux source runtime + kernel boundaries | 31 passed |
| Installed Linux Diana/native source/configuration pipeline, export and resume | 65 passed |
| Installed Linux full suite, with native integration opt-ins off | 2321 passed, 118 skipped, 276.10 seconds |
| Fresh installed macOS full suite | 2372 passed, 64 skipped |

The Linux checks include scientific imports, real Node worker threads,
private-read/root-write/network/process/signal denial, Unicode/spaced paths,
ignored-loader rejection before candidate execution, resource limits and owned
process cleanup. The source/configuration pipeline tests also exercise rejected
promotion, altered model/benchmark/repeats, canonical export and no-op resume.
The successful full-suite run kept the native integration opt-ins off; those
actual worker/kernel checks were independently enabled in the focused suites
above. Skipped optional backends are not acceptance passes. The first full-suite attempt
also exposed two test-setup omissions: the copied test tree had no Git metadata
(14 failures), and the locked optional GEPA package was absent (1 failure).
The test snapshot's Git metadata and that existing exact-pinned package were
supplied without changing runtime source or scientific results. Full regression
needs the documented development extras, not just the Meta-Harness runtime extras.

Earlier attempts were preserved: one private owner log-name collision stopped
before dispatch; an initial real attempt failed model networking because the
server-required proxy was not explicit in YAML. The completed run used a new run
ID/output after fixing that configuration, with unchanged model and search
budgets. Linux testing also exposed the preload whitespace issue and a watchdog
race that could misclassify expired verifier-idle time as candidate failure;
both now have regression coverage.

Private raw responses, credentials, machine-specific paths and full experiment
directories are intentionally not published. The public recipe still needs the
caller's clean source snapshot, original assets, installed runtime and entitled
model account. A passing YAML compilation is not a substitute for those checks.
