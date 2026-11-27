> Historical example commands: the Python/YAML example runners in this guide are retired. Use the [current shell launcher guide](../guides/quickstart.md) for new runs; historical commands require the [original source](https://example.invalid/private-reference).

# Target workspace and controlled services

AlphaHebe changes candidates, not the consumer checkout. The caller supplies a
revision-pinned `SourceTree`, `TargetWorkspace`, trusted runtime/service bindings,
and an independent scorer. None of these contracts name a business domain.

## Exposure and mutation

`TargetWorkspace` declares exact mutable and read-only paths, a Python entrypoint
and function. Its snapshot excludes every unlisted path. Existing protected and
secret path checks apply to both exposure classes; reference access is not a
secret-read permission. Missing files, overlap, invalid Python and non-UTF-8
content fail before model invocation.

Use `workspace.adapter()` for candidate proposals and
`read_only_context=workspace.context(seed)` in `AgentWorkflowOptimizer`. Its
`read_context` tool serves detached references and its journal identity includes
their digest. GEPA and Meta-Harness use the same fixed mutable components; auto
mode can choose/switch methods without gaining additional file permissions.
The existing source artifact adapter validates candidate diffs again when
retaining them. Context is explicitly authorized by the caller; the optimizer
does not discover arbitrary files from the host.

`workspace.execute` sends only the declared Python files and caller-projected
public input to a runtime. Markdown references are optimizer-only. This adapter
does not support runtime data files, package installation, or file creation and
deletion. Dependencies belong in the immutable container image. Other language
or execution adapters remain separate; this is not a universal Python-only
restriction on AlphaHebe.

## Model-using Python workflows

The [source-service example](https://example.invalid/private-reference)
wraps the installed `DockerSourceRunner` in its example-local `ServiceSourceRunner`.
Bind named `HostService` callbacks outside the candidate, with an explicit
identity for model/provider, settings and request schema. A callback validates
the entire untrusted payload and enforces the supplied transport timeout.
Endpoints, credentials, scorer
answers and tool implementations with host privileges never come from candidates.

Candidate code uses `from hebe_services import call`, then
`call("authorized-name", payload)`. This is a deterministic continuation protocol:

1. A fresh offline, resource-limited container requests a named service.
2. The host validates its authorization/size/budget and invokes the trusted callback.
3. A new container replays the candidate with **only that execution's** recorded
   responses. Identical prefix requests reuse responses; they do not call models
   again. The first new call continues the process.
4. Final output is untrusted and scored independently outside the candidate.

Branching, loops and changed tool implementation are possible within declared
source files. Computation between calls must be deterministic. Random/time-based
replay divergence is an error, not a silent retry. There is no persistent external
side effect or arbitrary network access. This is not an interactive general OS
agent runtime. Candidate code could fabricate output; it cannot fabricate an
independent passing score or a host-recorded model call.

`max_calls` bounds host invocations; each container and callback has its own
deadline. The enclosing evaluator must budget for all continuations. AlphaHebe
does not pretend it can interrupt arbitrary synchronous Python callbacks.
`on_event` can persist service start/completion/failure before side effects;
protect these records as experiment data. They must not be committed when they
contain private tasks. A transport or candidate failure raises, never becoming a
normal zero-score observation.

## Public acceptance

`examples/integrations/pi_source_modules.py` uses the workspace contract with real Pi
optimization and separately scored mutable workflow/tool code.
`tests/fixtures/legacy_examples/integrations/service_source_smoke.py` checks real model access through the source
runner. It uses public constructed inputs and explicitly supplied credentials:

```sh
python tests/fixtures/legacy_examples/integrations/service_source_smoke.py --image sha256:YOUR_IMAGE_DIGEST \
  --sdk-path /path/to/node_modules/@earendil-works/pi-coding-agent \
  --codex-auth-file /path/to/authorized/auth.json --model YOUR_MODEL \
  --output /private/run/service-smoke.json
```

This checks candidate effectiveness, not benchmark quality. The baseline requests
`ALPHA`; the changed workflow requests `BETA`. Each gets a fresh target Pi session,
no optimizer Skills/history, and one actual model call. The Docker regression also
checks a two-call workflow and a changed arithmetic operation with distinct
containers and no duplicate service invocation.

Business acceptance additionally requires authorized upstream inputs for every
optimized component and an approved isolated runtime. A frozen downstream input
alone cannot prove that an upstream component was rerun. Those gates remain
consumer-specific configuration/evidence, not framework code.

## Linux execution without Docker

The source-service example can use `NamespacePythonRunner` with a
`NamespaceProgramConfig` instead of the Docker backend. It runs bounded Python
functions with the same controlled service protocol. No daemon, root login,
package installation or writable cgroup is needed.
The tested platform is Linux x86-64 with unprivileged user/mount/PID/network/IPC/UTS
namespaces, util-linux `unshare`/`setpriv`, `mount`/`chroot`, and libseccomp 2.5.
Missing facilities fail; there is no ordinary-process fallback.

The caller explicitly authorizes a Python software prefix and system library
directory. They must contain trusted runtime software, never private project data
or credentials. The runner exposes only its interpreter and library directories,
read-only, with runtime site-packages masked. It fingerprints that visible software
and rejects subsequent inventory changes. It does not install candidate dependencies.

When `system_lib` is omitted, runner construction selects `/usr/lib64` or the
host Python's standard multiarch library directory only when it contains
`libseccomp.so.2`; missing libraries cause an explicit error. An explicit
`system_lib` remains authoritative. The resolved directory is recorded in the
runtime identity and appears at the private chroot's `/usr/lib64`, `/lib64` and
`/lib` aliases with the same read-only mount. These aliases support the standard
dynamic loader paths without exposing more host directories. The supplied Python
prefix must contain its interpreter and standard library under `bin/python` and
`lib/python*`; a venv that relies on an external base standard library is not a
self-contained runtime. Actual loader and namespace checks remain required for
each supplied runtime.

Every execution has an empty host mountpoint and a private tmpfs root. Only `/tmp`
is writable. Host home, project, procfs and credential files are absent. The target
is PID 1 in its namespace, receives a cleared environment and no inherited file
descriptors except its input/output pipes. Capabilities are dropped and no-new-
privileges plus seccomp deny process/thread creation, exec, sockets, namespace/mount
changes, ptrace, kernel-key operations and io_uring. This is an OS-level boundary,
not a Python import or AST restriction; it still shares the host kernel.

The deliberately supported profile is **single-process, standard-library Python**.
It uses hard address-space, CPU-time, file-size, open-descriptor and core-dump
limits, bounded tmpfs, bounded output, and an external wall-clock deadline. CPU
time is not a cgroup CPU-rate quota. There is no claim of aggregate multi-process
resource enforcement: creating processes or threads is forbidden. A target that
needs native dependencies, subprocess tools or persistent side effects needs a
different explicitly authorized runtime rather than silently weakening these limits.

The launcher is parent-death-bound; wall-time/output failure kills its process
group, and namespace-init death kills namespace descendants. Candidate setup and
runtime failures never become successful measurements. Output limit configuration
must accommodate actual serialized service requests: preserve full authorized
evidence or fail, never truncate it silently.

Run the opt-in, public constructed regressions on the intended Linux host:

```sh
ALPHAHEBE_NAMESPACE_RUNTIME=/path/to/authorized/python-prefix \
  python -m pytest tests/integration/diana/harnesses/test_namespace_program.py -q
```

These tests exercise kernel boundaries and service composition, not business
accuracy. Consumer records and their derivatives remain in the consumer's approved
data environment; only generic code and public fixtures belong in this repository.
For real-model public acceptance, the same `service_source_smoke.py` command
accepts `--namespace-runtime /path/to/authorized/python-prefix` instead of
`--image`; declaring both is rejected before execution.
