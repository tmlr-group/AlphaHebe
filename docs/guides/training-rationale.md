# Human rationale in training feedback

An authorized training explanation is supervision for diagnosis and repair, not
input to the target executor. Keep it separate from model-generated reasoning.

The experiment composition owns dataset access and field mapping. Verify the
dataset digest, unique task identity and label association before joining notes.
Do not depend on a public-task projection to retain private annotations.

```python
from alphahebe.optimization.evidence import training_rationale

# All names below are caller configuration, not framework-specific task fields.
annotation = training_rationale(
    raw_record,
    field=config.rationale_field,
    source=config.dataset_digest,
    record_id=task_id,
)

# First execute the target with its public input only, then score independently.
# Enrich only authorized train feedback; never add this to public_input.
if batch.split == "train":
    example_feedback["human_rationale"] = annotation
```

The projection preserves text verbatim and records `present`, `empty` or
`missing`, its source, source field and record ID. It rejects nontext values.
Bind the annotation digest into the experiment/journal identity so a changed
explanation cannot silently reuse earlier search history.

Instruct diagnosis to compare the human's grounds with actual input evidence
and the model's explanation, not merely seek the target label. Distinguish the
human's stated rationale from the optimizer's own hypothesis. Report conflicts
or missing rationale rather than inventing it or treating it as unquestionable.
Learn general rules; do not copy case-specific answers into candidates.

For both GEPA and Meta-Harness in ordered-batch auto mode, training examples are
available through the evidence tools. Selection measurements expose scores and
evidence references, not annotation text. This is not automatic dataset access:
consumers must explicitly supply the authorized training projection.

Before a new run, audit a real training example and verify exact annotation
preservation and absence from executor inputs/messages. A replay wiring audit
does not prove a model has consumed the new feedback or that optimization improved.
