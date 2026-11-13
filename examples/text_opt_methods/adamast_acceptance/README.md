# Diana AdaMAST comparison

This is the Hebe port of the three constructed task families and disjoint
task-generation ranges from [Apollo #441](https://example.invalid/private-reference)
by tsrigo. It uses one Diana Pi harness, an integer answer contract and Diana's
numeric scorer. The Apollo solver-reviewer topology, JSON check field and
experimental Codex taxonomy transport are retired for this profile.

The primary comparison uses the released frozen MAST taxonomy. The native
discovery run records generated-taxonomy agreement separately. Semantic
review is required before using a generated taxonomy in a subsequent
comparison. The example retains all four splits and two GEPA seeds. Both arms
share the same Pi recipe, search budget and independent promotion gate.
Only the diagnosis arm supplies the bounded diagnosis summary to GEPA.
The extra judge calls contribute to its inference cost.

Install Hebe with its approved Diana wheel and the `gepa` and `adamast` extras.
Use the specified immutable ARM64 harness image and a local Qwen endpoint
reachable on the configured port from the evaluator and its Podman tasks.
Set `DIANA_LOCAL_API_KEY` and `OPENAI_API_KEY` for the local endpoint,
`OPENAI_BASE_URL` to the evaluator-visible URL, and
`HEBE_ACCEPTANCE_MODEL_PORT` if the endpoint uses a port other than 18950.

```bash
python -m examples.text_opt_methods.adamast_acceptance.experiment discover "$RUN"
python -m examples.text_opt_methods.adamast_acceptance.experiment compare "$RUN"
python -m examples.text_opt_methods.adamast_acceptance.experiment heldout "$RUN"
python -m examples.text_opt_methods.adamast_acceptance.experiment audit "$RUN"
python -m examples.text_opt_methods.adamast_acceptance.generate \
  --traces "$RUN/discovery-traces.jsonl" --output "$RUN/taxonomy-run" \
  --model qwen3.8-27b-fp8 --max-rounds 5 --max-output-tokens 4096
```

Run the commands serially when using one local model worker. An invalid
provider JSON object stops native generation and leaves a review receipt.

Use a fresh run directory. The protocol records the split, model revision,
budget and serving policy before the first evaluation. Compare records a
failed arm explicitly. A missing arm remains missing in the held-out analysis.
The first held-out task per family is selected before outcomes for two
independent judge calls per selected arm and seed. Review actual traces and
the corresponding scored outcomes to audit diagnosis validity and repairs.
Agreement by itself measures consistency.

The output directory is private. It contains evaluator answers, promotion
configuration, raw traces and model inputs. Share an aggregate report and an
evidence index appropriate to the intended readers.
