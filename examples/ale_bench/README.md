# ALE-Bench Lite text optimization (#142)

`run_gepa.sh` and `run_meta_harness.sh` launch the existing matched protocol, one explicit `--task` at a time. The ten admitted task IDs are ahc008, ahc011, ahc015, ahc016, ahc024, ahc025, ahc026, ahc027, ahc039 and ahc046.

```bash
bash examples/ale_bench/run_gepa.sh --help
```

Provide `--config` (start with [ale_matched.json](ale_matched.json)), `--task`, a fresh `--output`, `--solver-image` and `--solver-api-base`. Supply the selected reflection/proposer endpoint; Meta-Harness additionally requires the pinned SDK and lock paths. See [matched protocol, budgets, prerequisites and recovery](../_shared/skydiscover/PROTOCOLS.md). `pi_*` YAMLs retain their separate historical comparison protocol and are not interchangeable with #142.

The migration retains score rules, public feedback, private-audit isolation and budget limits. Existing interrupted runs require their original implementation identity.
