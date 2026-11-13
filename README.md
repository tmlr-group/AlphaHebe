# AlphaHebe

AlphaHebe improves model, prompt, workflow and source artifacts through bounded
methods, reproducible experiments and durable evidence. Core supplies shared
mechanisms. Diana is an optional installed evaluation/native-capture provider;
Apollo is a separate optional native training provider. The minimum application
uses Hebe and Core. Neither provider is a submodule or a required sibling checkout.

[Install](INSTALL.md) · [Develop](DEVELOPMENT.md) · [Examples](examples/README.md) ·
[Architecture](docs/architecture/ownership.md) · [Documentation](docs/README.md)

## Runtime ownership

`improvement_service` exposes versioned in-process operations. `workflows`
composes fixed recipes and adaptive decisions over the same durable job/run
records. `model_opt_methods` owns model-update semantics; `text_opt_methods` owns
prompt, skill, workflow and source search. `backends` adapts training frameworks;
`integrations` consumes optional public provider APIs. Artifacts, evidence,
control, search and runs retain their own policy and history responsibilities.

A method grants no additional mutation or execution authority. Protected final
evaluation does not become optimizer feedback. A failed or uncertain execution
is not a successful zero score; valid no-improvement remains a separate outcome.
Old histories stay readable, while implementation-bound continuation refuses a
changed source identity.

## Start with an explicit profile

Use [INSTALL.md](INSTALL.md) and an approved offline wheel combination. Do not
install first-party source trees through `PYTHONPATH` or initialize provider
submodules. The [offline distribution guide](docs/development/artifact-distribution.md)
explains hash verification and the independently reported hosted CI prerequisite.

For a fixed recipe, install the CLI extra in the selected profile, then validate
without model execution:

```bash
python -m alphahebe.workflows.fixed examples/workflows/fixed/numeric.yaml --validate
```

For a constructed improvement walkthrough from the source-distributed examples:

```bash
python -m examples.workflows.improver_agent_fixture --output /path/to/new/fixture-run
```

This fixture is not real adaptive optimization. See the [example map](examples/README.md)
for independent basics, method recipes, workflows and optional integrations.
[Baseline presets](configs/baselines) remain the experiment configuration authority.

### Apple Silicon SFT

The optional `apple-metal-sft` profile runs text-only, single-device SFT on
PyTorch MPS. `alphahebe.improvement_service.api.run_apple_metal_sft` accepts a
hash-bound `SFTDataset` and a verified local Hugging Face safetensors checkpoint.
The profile supports unsharded checkpoints up to 50 million tensor elements,
training batches up to 16 MiB, and optional `[rank, alpha]` LoRA with rank up to
64. It publishes a full safetensors checkpoint and a JSON receipt in a new
output directory. The pinned Torch build requires Python 3.11 or newer. This
profile was verified on Python 3.13.

A cancellation callback is checked before optimizer steps. On cancellation the
owned output directory retains the original request and batch plus optimizer,
model, and RNG state. Resume with the same request and `resume=True`. Keep the
output directory under the control of the training caller. Recovery uses the
most recent cooperative cancellation point.

With the profile and compatible Core, Apollo and Diana wheels installed, run
the [offline acceptance example](examples/model_opt_methods/verify_apple_metal_sft.py)
to generate a tiny model locally, train it, load both checkpoints through Core
for Apollo execution, and score the saved answers with Diana.

## Development and acceptance

Tests live in `tests/unit`, `tests/contracts` and `tests/integration`, with shared
inputs in `tests/fixtures`. [Development](DEVELOPMENT.md) describes focused checks,
full Mac Python 3.10/3.13 validation and independently installed wheel proof.
[Acceptance profiles](configs/acceptance) describe prerequisites and commands;
they do not authorize model services, containers, GPU training or paid providers.

[Linux records](docs/validation/refactor/server-acceptance-20261105.md) retain their
exact tested revisions and owner deferrals. A new structural candidate requires
its own installed qualification and does not inherit a complete Linux pass.

The [migration record](docs/migrations/repository-layout.md) maps old source/test/
example paths. The [0.2 breaking migration](docs/migrations/canonical-only-0.2.md)
removes old module/command paths completely and lists their canonical replacements.
The [previous overview](docs/archive/readme-before-final-layout.md) is archived
unchanged from main `8295d614669fdc4d0b05d55666f4deb98fcaea66`; use current navigation
for current commands and paths.
