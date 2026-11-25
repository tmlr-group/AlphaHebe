# Validate and inspect a first Hebe run

Use the [CLI Quickstart profile](../../INSTALL.md#create-a-clean-quickstart-environment).
For the unified plan and example programs below, install the current Hebe
checkout as shown there. These commands need the Core, CLI and Hebe packages,
PyYAML and the checked-out recipes. The plan compiler and scripted decisions
require no Diana wheel, Node runtime, model endpoint or training device.

## Validate a fixed recipe

From the repository root with the clean environment active, run:

<!-- quickstart-check: hebe-fixed -->
```sh
python -I -m alphahebe.workflows.fixed examples/workflows/fixed/numeric.yaml \
  --validate > "$quick_root/fixed-config.json"
python -m json.tool "$quick_root/fixed-config.json" >/dev/null
```

Success means exit status zero and a normalized `configuration` object
in `fixed-config.json`. The command checks the fixed recipe and prints its
configuration. The output file is created by the shell redirection.

## Resolve a unified baseline plan

<!-- quickstart-check: hebe-plan -->
```sh
python scripts/run_baseline.py validate \
  --config configs/baseline/agent_driven.yaml \
  --output "$quick_root/plan"

python -I - "$quick_root/plan/execution-plan.json" <<'PY'
import json
from pathlib import Path
import sys

plan = json.loads(Path(sys.argv[1]).read_text())
config = plan["configuration"]["configuration"]
assert plan["route"] == "agent"
assert config["search"]["max_trials"] == 6
assert config["execution"]["repeats"] == 1
print("agent route, 6 maximum trials, 1 repeat")
PY
```

| File under `plan/` | What to inspect |
| --- | --- |
| `requested-config.json` | The submitted configuration. |
| `resolved-plan.json` | The resolved plan whose digest the command prints with `status: validated`. |
| `execution-plan.json` | The selected agent route and normalized configuration sent to its owner. |
| `capability-matrix.json` and `option-ledger.json` | Supported route inventory and ownership of configuration options. |

This stage compiles a plan. It does not dispatch the optimizer or publish an
experiment result. Use [baseline configuration](../baseline-migration.md) for
the appropriate `run` and `report` commands after choosing a real workload.

## Run the scripted improvement walkthrough

<!-- quickstart-check: hebe-walkthrough -->
```sh
python -m examples.workflows.improver_agent_fixture \
  --output "$quick_root/walkthrough" > "$quick_root/decisions.txt"
cat "$quick_root/decisions.txt"
```

Expect five scenario sections. Insufficient evidence and invalid configuration
end in `stop`. Tool failure, budget exhaustion and plan revision end in
`retain`. Each scenario writes one `campaign-scenario-*.jsonl` journal under
`walkthrough/journal/`. For example, the budget exhaustion journal records
`submission_accepted` and subsequent `decision` events. The example reopens
the journals through the history reader. The decisions and measurements are
scripted fixtures.

The fixed validator, unified plan check and five scenarios were exercised in
a fresh macOS arm64 Python 3.13 environment using reviewed Core and CLI wheels
and editable Hebe.

## Troubleshoot and continue

| Symptom | What to check |
| --- | --- |
| `No module named alphacore_cli` | The fixed workflow command uses the Core CLI. Install the CLI profile, then check `python -m pip show alphacore-cli` in the active environment. |
| `No module named examples` or recipe file missing | Run the source-distributed examples from the Hebe checkout used for the editable installation. The examples and top-level configs ship with the source tree. |
| Plan validation reports a setting belongs to a different owner | Check `method`, `mode` and the chosen `pipeline` or `campaign`. Use the owning section for budgets and controls. [Configuration reference](../baseline-migration.md#independent-configuration-owners) |
| Output belongs to another resolved plan | Use a fresh `--output` for an independent run. For an intentionally resumed optimization, check that workload's identity and checkpoints before dispatch. |
| A live Diana run rejects the provider | Verify both the wheel identity and the trusted package files against this checkout's admitted provider. [Diana provenance](../development/package-provenance.md) |

For live optimization, select the supported method/target pair and prepare its
evaluator and engine. Inspect the run history for measured trials and a
recorded selection or promotion outcome. For training, use the selected
device and backend profile and check its published checkpoint and receipt.
[Route inventory](../baseline-capability-matrix.md) · [Improvement service](improvement-service.md) · [Model learning](model_learning.md)
