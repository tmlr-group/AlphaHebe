> Historical example commands: the Python/YAML example runners in this guide are retired. Use the [current shell launcher guide](quickstart.md) for new runs; historical commands require the [original source](https://example.invalid/private-reference).

# Source-level Pi harness optimization

The `pi-native-program` YAML adapter supports two distinct candidate forms:
configuration search over declared fields, and source search over allowlisted
files in a clean pinned Git workspace. `search.method` chooses a strategy, not
extra source or execution permissions. The source example uses Meta-Harness.

This path requires an enforced platform isolation backend, the fixed Node/Pi
runtime and the original prepared benchmark catalog. The same Python/YAML entry
selects macOS Seatbelt or Linux bubblewrap + seccomp. Linux requires `bwrap`, `cc`,
runtime `libseccomp.so.2` and permitted namespaces; see the
[tested Linux setup and limitations](../validation/pi-linux-source-validation.md). Windows is
unsupported. This path does not require Docker, Podman or a VM. It edits
Pi harness **application code**, not the installed Pi SDK, authentication bridge,
verifier, sandbox, dependency lock or runtime bootstrap. JS/MJS are supported;
TypeScript is explicitly rejected until a pinned isolated loader is supported.

Complete [first-time runtime and original-asset setup](pi-native-program-recipes.md#first-time-setup)
before starting. Both roles in the source YAML explicitly declare your Node, pinned
SDK directory and authorized auth-file reference; no machine-specific cache is
discovered. The same guide supplies a no-model preparation command for an original
Circle Packing catalog from your own pinned SkyDiscover checkout. This source
recipe does not ship a prebuilt catalog or depend on a private benchmark overlay.

## Prepare the source baseline

From the AlphaHebe checkout, create a dedicated workspace outside this checkout:

```sh
mkdir -p ../workspaces/pi-source-harness
cp tests/fixtures/legacy_examples/integrations/pi_harness/*.mjs ../workspaces/pi-source-harness/
git -C ../workspaces/pi-source-harness init
git -C ../workspaces/pi-source-harness add .
git -C ../workspaces/pi-source-harness commit -m "Seed Pi source harness"
git -C ../workspaces/pi-source-harness rev-parse HEAD
```

Use that exact commit in `tests/fixtures/legacy_examples/workflows/fixed/pi-source-program.yaml`. Point its
catalog to prepared original assets, supply existing authorized model credentials
by reference, and use a new run ID/output. No dependency installation takes place
during a trial. The workspace must be clean at the declared commit.
Git must have your author name/email configured for the explicit seed commit.
Do not edit Pi's installed SDK or create the baseline inside the AlphaHebe checkout.

```sh
python -m alphahebe.workflows.fixed tests/fixtures/legacy_examples/workflows/fixed/pi-source-program.yaml --validate
python -m alphahebe.workflows.fixed tests/fixtures/legacy_examples/workflows/fixed/pi-source-program.yaml
```

The second command runs in the foreground. Keep that terminal open, or use the
optional host-owned launch below instead. Never launch a foreground run and a
background owner against the same recipe/output. `--validate` has no effects; each
actual run needs one owner.

`--validate` compiles YAML without loading assets or contacting a model. Actual
execution also validates source, runtime, isolation, assets and model binding.
A compiled configuration is not an experiment result.

## Long runs and host-owned lifetime

For a run that must survive the initiating terminal or chat session, use one
host-owned supervisor. On Linux, use the server's existing scheduler or supervisor
with an explicit environment interpreter, working directory, recipe and private
logs; disable automatic retries and verify survival independently. Do not reuse
the macOS plist below on Linux or assume that SSH detachment establishes ownership.

On macOS, a user-level LaunchAgent can own the run. After installation, asset
preparation, baseline setup and
configuration validation, run this generator from your AlphaHebe checkout with
the intended Python environment active. It only creates a private plist and log;
it does not launch the experiment. All paths come from your environment, not a
particular developer's machine.

```sh
python - <<'PY'
import os
import plistlib
import shlex
import sys
from pathlib import Path
from uuid import uuid4

cwd = Path.cwd().resolve()
recipe = (cwd / "tests/fixtures/legacy_examples/workflows/fixed/pi-source-program.yaml").resolve(strict=True)
interpreter = Path(sys.executable).absolute()  # Preserve the selected Conda environment.
directory = cwd / "runs" / f"pi-source-owner-{uuid4().hex}"
directory.mkdir(parents=True, mode=0o700)
log = directory / "owner.log"
log.touch(mode=0o600, exist_ok=False)
label = f"org.alphahebe.pi-source.{uuid4().hex}"
plist = directory / "owner.plist"
plist.write_bytes(plistlib.dumps({
    "Label": label,
    "ProgramArguments": [str(interpreter), "-m", "alphahebe.workflows.fixed", str(recipe)],
    "WorkingDirectory": str(cwd),
    "EnvironmentVariables": {
        "HOME": str(Path.home()),
        "PATH": os.environ.get("PATH", os.defpath),
        "PYTHONSAFEPATH": "1",
        "PYTHONUNBUFFERED": "1",
    },
    "RunAtLoad": True,
    "KeepAlive": False,
    "StandardOutPath": str(log),
    "StandardErrorPath": str(log),
}))
plist.chmod(0o600)
service = f"gui/{os.getuid()}/{label}"
print(f"launchctl bootstrap gui/{os.getuid()} {shlex.quote(str(plist))}")
print(f"launchctl print {shlex.quote(service)}")
print(f"tail -n 30 {shlex.quote(str(log))}")
print(f"launchctl bootout {shlex.quote(service)}")
PY
```

Run the printed `bootstrap` command **once**, then inspect the service with
`launchctl print` and read its log. Inspect again from a new terminal after the
initiating session ends; a generated plist alone is not evidence of survival.
The environment records only paths and process settings, never token values;
any required proxy remains explicit in YAML. Keep the installed code, YAML,
baseline, SDK and evaluation assets unchanged while the run is active.

`KeepAlive: false` prevents automatic resubmission after exit. This minimal
LaunchAgent owns process lifetime, not an additional whole-run deadline or
resource watchdog; the configured harness/native limits still apply. After
completion, unload the exact service with the printed `bootout` command. For an
intentional stop, inspect the log and owned child-process cleanup before any
recovery. Never `kickstart` a completed job or start a second owner against its
output. Use a new run ID/output for a new experiment; explicit resume requires
the unchanged recipe and reconciled original effects described below.

## Who owns each setting

| Setting | Actual owner |
| --- | --- |
| `candidate.options.workspace`, `revision` | Immutable initial source snapshot in CAS |
| `candidate.options.mutable_files` | Exact whole-file replacement allowlist |
| `execution.options.harness.entrypoint` | Fixed launcher binding, not candidate authority |
| `execution.options.harness.*` | Node sandbox, source/model/tool budgets and output bounds |
| `models.target` | Fixed model provider, exact model, effort and authorized credential reference |
| `execution.options.native.*` | Final generated Python program's existing sandbox |
| `search.*` | Optimizer iteration, proposal, tool and repair budgets |
| `acceptance` | Independent comparison and selected-version audit/export |

Configuration candidates use `agent` plus `mutable_paths`. Source candidates use
`workspace`, `revision` and `mutable_files`. The two forms cannot be mixed. The
fixed dependency/runtime and entrypoint are recorded separately from editable
files. Unsupported source syntax or conflicting configuration fails explicitly.

The whole-source deadline is the minimum of the configured target timeout,
harness timeout and remaining outer evaluation budget. The provider request
timeout bounds an individual request. Source mode does not inherit the old
declarative one-to-three-stage limit. Model call budgets are enforced by the
trusted broker. Tool budgets count tool-call blocks actually returned by that
broker, not arbitrary local JavaScript helper invocations. Local computation
remains subject to whole-process time and resource bounds.

The source recipe explicitly sets `models.optimizer.timeout_seconds: null`:
there is no total optimizer-session wall-clock deadline. This is useful for
measuring how long an iteration actually needs; it does **not** disable the
individual request timeout, target/harness deadline, generated-program deadline,
or `execution.timeout_seconds` for each Diana evaluation/trial. Iteration,
proposal, tool-call, retry and resource budgets remain enforced. An optional
finite optimizer timeout, such as `900`, bounds that session rather than the
entire campaign. Changing it changes run identity; do not edit an active recipe
or resume an old timed run under the new setting.

Syntax/path/size violations are rejected as proposals before target dispatch.
A source runtime, provider, isolation or evaluation failure remains failed
evidence with no invented score; the current common batch controller fails
closed on such an execution rather than automatically ranking it or converting
it to a scored zero. Configured repair checks do not waive that distinction.

## Execution and evidence boundary

The optimizer proposes complete replacements of the allowed source files.
Hebe retains source versions and parent lineage; each target sample loads an
isolated copy of that exact source. The source must pass the platform's isolation
preflight before execution: macOS uses Seatbelt, Linux uses bubblewrap + seccomp.
The isolated process has no real credential, host HOME, direct model networking
or private evaluator access.
Existing Codex login is consumed only by a separate trusted model broker, which
owns actual model/effort selection and request validation. The candidate talks
to it over bounded IPC, not an exposed network proxy.

The host records actual source/entrypoint/runtime identity, model requests and
responses, budget consumption and final answer bytes. Candidate-emitted logs
are untrusted debug material; they cannot establish a score, cost, or model
identity. The submitted Python program is executed by the existing native runner
and scored by the unchanged original verifier. Protected final-audit evidence
never becomes optimizer feedback.

## Retention, rollback and resume

Source snapshots, attempts, evaluations, promotion outcomes and selected exports
reuse the existing durable repository. Exported source must round-trip to its
canonical CAS version; historical versions do not depend on the original Git
workspace still existing. Replay needs the matching fixed runtime, model binding
and original evaluation assets; model outputs need not be numerically identical.

Explicit resume of a sealed completed run must not redispatch an optimizer,
source harness, provider request or protected evaluation. Changed code, source,
models, effort or budgets need a new run identity. Ambiguous dispatches require
reconciliation, not silent resampling.

Manual artifact restore and scientific promotion are separate operations. A
manual restore changes the current-version pointer; it must not rewrite an
independent promotion decision to claim a different winner. Validate sealed
resume before a manual restore, or demonstrate rollback in a separate copied
repository/fork so the real experiment remains frozen and reproducible.

## Acceptance scope

Software checks include real isolated Node/Pi execution with constructed local
provider responses, source mutation and actual behavior changes, credential and
private-file canaries, model/permission/budget override rejection, process cleanup,
CAS/export integrity, explicit source replay and no-op sealed resume.

A separate live acceptance run must use new source/config/output and the requested
Codex login, exact GPT-6-luna with medium effort, one Meta-Harness iteration and
the original Circle Packing verifier. A changed source candidate must actually
execute; a changed comment/hash alone is insufficient. Retaining a baseline or
no quality gain is a valid result, but missing source dispatch, failed evaluation
or invented evidence is not successful end-to-end acceptance. Software tests and
a passing engineering loop are not benchmark-quality or generalization claims.
