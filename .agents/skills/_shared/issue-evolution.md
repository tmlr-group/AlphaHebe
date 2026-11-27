# Make an issue actionable

This writing reference complements the issue template. Keep a concise overview
and link details only when they help implementation or acceptance.

| Starting problem | Useful revision | Acceptance evidence |
| --- | --- | --- |
| A broad proposal without an owner | Put the outcome, owner, scope and non-goals first | The reader can identify the decision and responsibility |
| An ambiguous evaluation setting | Name each protocol profile and pin its authority and parameters | Two evaluators cannot be silently compared across different profiles |
| A dataset request without units | Define dataset units, splits, demonstrations and evaluation episodes | Preparation and evaluation agree on the same inputs and seed semantics |
| Unclear evaluator/backend ownership | Define typed inputs, outputs, operations and terminal states | A conformance check exercises each boundary |
| A long design draft | Separate a short overview from detailed tables and references | A reviewer can find the contract and closure criteria quickly |

For each substantial edit, ask which ambiguity it removes, which decision or
boundary it clarifies and which evidence can verify it. Avoid making the issue
longer when the edit only changes style.

1. Lead with a decision or observable outcome, not aspirations.
2. State authority and ownership before implementation details.
3. Define vocabulary where neighboring components could disagree.
4. Separate current implementation from proposed requirements.
5. Convert review questions into concrete contracts or acceptance criteria.
6. Link official pinned sources and explain the behavior they establish.
7. Keep evidence and closure conditions concrete; omit irrelevant sections.
8. Name distinct valid profiles and prohibit silent cross-profile comparisons.
9. Keep the overview concise and the implementation references complete.
10. Preserve unresolved conflicts with an owner and next step.
