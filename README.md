<h1 align="center">
  <img src="docs/assets/alphahebe-logo.png" alt="AlphaHebe logo" width="160"><br>
  AlphaHebe
</h1>

**Bounded improvement of prompts, skills, workflows, source and model checkpoints.**

AlphaHebe proposes and evaluates candidate changes, keeps each candidate and its
evidence, and records which version was retained or promoted. Use it to run a
fixed optimization recipe, control a measured adaptive campaign, or train and
evaluate a new checkpoint through an explicitly selected backend.

[Installation](INSTALL.md) · [Quickstart](#quick-start) · [Documentation](docs/README.md) · [Public interfaces](docs/architecture/public-interfaces.md) · [Development](DEVELOPMENT.md)

[Workflows](#how-it-fits-together) · [Repository layout](#repository-layout)

## How it fits together

| Goal | Example composition | What you get |
| --- | --- | --- |
| [Optimize a harness](#optimize-a-harness) | AlphaHebe + AlphaCore + AlphaDiana | A versioned prompt, workflow, or source candidate and the measurements behind the selection. |
| [Train a model](#train-a-model) | AlphaHebe + AlphaCore + AlphaApollo + AlphaDiana | An authorized training batch, a checkpoint, and a training receipt. |

Solid arrows show requests or data handoffs. The dashed arrow points to
AlphaCore, the shared runtime foundation. Choose the exact package and provider
profile for the route you run. [Route inventory](docs/reference/baseline-capability-matrix.md)

### Optimize a harness

Bind a baseline and the part of the harness the optimizer may edit. In a
native AlphaDiana route, AlphaHebe materializes a candidate and sends it to
the configured evaluator. The returned trial evidence informs the next
proposal or selection. A protected promotion run, when configured, measures
the selected version with a separate workload. AlphaApollo prompt and
workflow artifacts use their own adapter contracts.
[Native harness profiles](docs/guides/native-harness.md) ·
[Meta-Harness smoke](docs/guides/native-meta-smoke.md) ·
[AlphaApollo artifact adapters](https://example.invalid/private-reference)

```mermaid
---
config:
  flowchart:
    rankSpacing: 32
    nodeSpacing: 28
    padding: 12
    wrappingWidth: 210
---
flowchart TB
    accTitle: Optimize a harness with AlphaHebe
    accDescr: AlphaHebe proposes a versioned harness candidate. In the illustrated route, AlphaDiana runs and scores the candidate. AlphaHebe uses admitted search feedback to iterate and records its selection. AlphaCore is the shared runtime foundation.

    subgraph WORKLOAD["Harness search"]
        direction LR
        HEBE["<b>AlphaHebe</b><br/>Propose candidate versions<br/>Record selection"]
        DIANA["<b>AlphaDiana</b><br/>Run the bound harness<br/>Score the trial"]
        HEBE -->|Candidate| DIANA
        DIANA -->|Trial evidence| HEBE
    end
    CORE["<b>AlphaCore</b><br/>Shared process and execution mechanisms"]

    WORKLOAD -.-> CORE

    classDef evaluation fill:#edf5ef,stroke:#658770,color:#1a3524
    classDef improvement fill:#f1ebf8,stroke:#856a9b,color:#362344
    classDef foundation fill:#efeef2,stroke:#766e81,color:#292332,stroke-width:2px
    class HEBE improvement
    class DIANA evaluation
    class CORE foundation
    style WORKLOAD fill:transparent,stroke:#8893a1,stroke-width:1px
```

### Train a model

Select the checkpoint, data, and training backend. In the cross-repository
supervised fine-tuning (SFT) example, AlphaApollo captures native tokens,
scores selected answers through AlphaDiana, and checks authorization and
checkpoint identity before exporting the batch. AlphaHebe trains on the
export and publishes a checkpoint and training receipt.
[Authorized SFT example](https://example.invalid/private-reference) ·
[Apple Silicon SFT](docs/guides/model_learning.md#apple-silicon-sft)

```mermaid
---
config:
  flowchart:
    rankSpacing: 32
    nodeSpacing: 28
    padding: 12
    wrappingWidth: 210
---
flowchart TB
    accTitle: Train on authorized AlphaApollo trajectories
    accDescr: AlphaApollo captures native turns and sends answers to AlphaDiana for scoring. AlphaApollo verifies authorization and exports the SFT batch to AlphaHebe. AlphaHebe trains and writes a checkpoint and receipt. AlphaCore is the shared runtime foundation.

    subgraph WORKLOAD["Authorized SFT handoff"]
        direction LR
        DIANA["<b>AlphaDiana</b><br/>Score answers"]
        APOLLO["<b>AlphaApollo</b><br/>Capture native turns<br/>Verify authorized export"]
        HEBE["<b>AlphaHebe</b><br/>Train and write a checkpoint"]
        DIANA -->|Scores| APOLLO
        APOLLO -->|Answers| DIANA
        APOLLO -->|SFT batch| HEBE
    end
    CORE["<b>AlphaCore</b><br/>Shared runtime foundation"]

    WORKLOAD -.-> CORE

    classDef application fill:#edf3fb,stroke:#6882a5,color:#192d49
    classDef evaluation fill:#edf5ef,stroke:#658770,color:#1a3524
    classDef improvement fill:#f1ebf8,stroke:#856a9b,color:#362344
    classDef foundation fill:#efeef2,stroke:#766e81,color:#292332,stroke-width:2px
    class APOLLO application
    class DIANA evaluation
    class HEBE improvement
    class CORE foundation
    style WORKLOAD fill:transparent,stroke:#8893a1,stroke-width:1px
```

The recorded SFT example checks parameter updates and reloads the resulting
checkpoint. Measure model quality separately by comparing the new checkpoint
with the baseline on held-out tasks. Native AlphaDiana scoring and sampling
also have a dedicated profile with installed-provider provenance checks.
[SFT validation record](https://example.invalid/private-reference) ·
[AlphaDiana evaluator and sampling](docs/guides/native-diana-evaluator.md)

## Inside an improvement run

1. **Resolve and bind.** A fixed recipe, method, or adaptive campaign binds
   the target, allowed edits or training recipe, evaluator, and compute
   limits. The resolved plan records the selected route and which component
   owns each option. [Baseline configuration](docs/guides/baseline-migration.md) ·
   [Improvement service](docs/guides/improvement-service.md)
2. **Measure and select.** Search operates on admitted evidence and immutable
   candidate versions. Record failed or uncertain executions separately from
   valid low scores. When protected promotion is enabled, the independent
   evaluation runs after search against the exact selected version.
   [Optimization modules](docs/architecture/optimization-modules.md)
3. **Inspect and recover.** Run history connects requests, artifact digests,
   measurements, and selection or promotion decisions. Inspect, export, or
   restore a recorded version through `RunRepository`. Continuation checks the
   saved implementation identity and checkpoints before dispatching work.
   [Candidate history](docs/architecture/version-history.md) ·
   [Optimizer recovery](alphahebe/optimizer/README.md)

### Method families

| What can change | Method families |
| --- | --- |
| System prompts and skills | GEPA/ComBEE, TextGrad, and SkillOpt. Each route defines its feedback and mutation constraints. |
| Workflow configuration or source | AFlow for supported workflow settings and Meta-Harness for a declared source entry point. |
| Model weights and checkpoints | SFT, DPO, GRPO, CoDaPO, RewardFlow, and OPD. Backend and data requirements depend on the method. |
| Choice of improvement actions | Fixed workflows and bounded adaptive campaigns select among admitted operations. |

Check the [route inventory](docs/reference/baseline-capability-matrix.md) for supported
method, target, and artifact combinations.

## Install

Use the profile for the Python API, CLI, native evaluation, or model training.
The profiles record compatible first-party wheels and additional endpoint,
harness, data, and device requirements. [Installation profiles](INSTALL.md#choose-an-installation)

## Quick start

Activate the [CLI Quickstart environment](INSTALL.md#create-a-clean-quickstart-environment).
From the source root that matches the installed Hebe wheel, validate the fixed
numeric recipe and save the normalized configuration.

```sh
run_dir="$(mktemp -d)"
python -I -m alphahebe.workflows.fixed examples/workflows/fixed/numeric.yaml \
  --validate > "$run_dir/fixed-config.json" &&
python -I - "$run_dir/fixed-config.json" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
assert isinstance(json.loads(path.read_text())["configuration"], dict)
print(f"Fixed recipe validated. Configuration saved to {path}")
PY
```

Success prints the path to `fixed-config.json` after checking its
`configuration` object. The full Quickstart also compiles a unified plan
and checks the journals from five scripted decision scenarios. [Offline Quickstart](docs/guides/quickstart.md) ·
[Example catalog](examples/README.md)

## Repository layout

```text
.
├── alphahebe/            Optimization package, APIs and packaged runtime resources
├── configs/
│   ├── baseline/         Unified method/mode configurations
│   ├── baselines/        Earlier arm presets and pinned experiment fixtures
│   └── acceptance/       Platform-specific bounded validation profiles
├── examples/
│   ├── basic/            Deterministic source and measurement examples
│   ├── workflows/        Fixed recipes and scripted/adaptive walkthroughs
│   ├── text_opt_methods/ Prompt, skill, workflow and source examples
│   ├── model_opt_methods/  Checkpoints, trajectory selection and training
│   ├── integrations/     AlphaDiana, Pi and other optional provider examples
│   └── validation/       Bounded scenario witnesses with explicit prerequisites
├── scripts/              Baseline runner, artifact tools and validation entry points
├── tests/                Unit, contract and integration checks and fixtures
├── artifacts/            Application and CI wheel manifests and registry settings
├── third_party/          Pinned verl and attribution for adapted source
├── docs/                 Guides, architecture, migrations and evidence
├── .agents/              Local development workflow skills and shared references
├── .claude/              Claude Code skill symlink -> ../.agents/skills
├── .github/              Artifact publication workflow
└── pyproject.toml        Distribution, optional profiles and packaged resources
```

### Inside `alphahebe/`

| Path | Responsibility |
| --- | --- |
| [`improvement_service/`](alphahebe/improvement_service/), [`workflows/`](alphahebe/workflows/) | Public service facade, fixed recipes, owned jobs and adaptive decisions. |
| [`experiments/`](alphahebe/experiments/) | Baseline configuration, route selection, effective plans and dispatch. |
| [`optimizer/`](alphahebe/optimizer/README.md), [`search/`](alphahebe/search/README.md), [`skills/`](alphahebe/skills/) | Optimizer sessions, method-independent trials and compute budgets, plus packaged optimization instructions. |
| [`artifacts/`](alphahebe/artifacts/), [`control/`](alphahebe/control/), [`evidence/`](alphahebe/evidence/) | Immutable versions and mutation, authorization and promotion, and what measurements cross each boundary. |
| [`runs/`](alphahebe/runs/) | Durable jobs and executions, lineage, history queries, replay linkage and recovery records. |
| [`text_opt_methods/`](alphahebe/text_opt_methods/), [`model_opt_methods/`](alphahebe/model_opt_methods/) | Concrete text/source algorithms, model-update semantics and data selection. |
| [`backends/`](alphahebe/backends/) | Optional trainer execution, model/checkpoint utilities and backend-owned recipes. |
| [`integrations/`](alphahebe/integrations/) | AlphaDiana, AlphaApollo, Pi, model transports and source/target workspace bindings. |
| [`_internal/`](alphahebe/_internal/) | Private shared helpers for source bindings, persistence and other implementation primitives. |

## Develop and validate

Use [Development](DEVELOPMENT.md) and the [test map](tests/README.md) for source,
installed-provider and platform checks. When an operation spawns child
interpreters, those children must resolve the same candidate and approved
providers. A source test and a separately installed wheel check exercise
different boundaries.

Use the [runtime map](docs/architecture/ownership.md) for current ownership and
the [0.2 migration](docs/migrations/canonical-only-0.2.md) for removed imports
and command paths. Older design documents and validation receipts are indexed
in the [documentation](docs/README.md).

[Apache 2.0 license](LICENSE) · [Notices](NOTICE.txt)
