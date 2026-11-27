---
name: dependency-feedback
description: Attribute authorized target feedback through an actual prompt/question/response graph and revise only its declared text variable.
---

# Dependency feedback for one prompt variable

Use this guidance only during the feedback/backward and text-update stages of a
bound prompt recipe. The caller supplies the exact variable, target response,
question and authorized development feedback through TextGrad's dependency graph.
Do not replace the target execution with a fresh answer of your own.

Trace each criticism to the supplied response and the component that could have
caused it. Distinguish execution failure or unavailable evidence from a measured
wrong answer. Do not invent missing traces, measurements or successful examples.
Preserve useful behavior demonstrated by the supplied evidence; explain any
tradeoff when an edit may invalidate it. Propose a general instruction change,
not a task answer, task ID, hidden reference, score or evaluator modification.

Respect TextGrad's requested output format and dependency roles. Numerical
aggregation, TGD ordering, batch sampling and admission are code-owned. A rewrite
cannot grant tools, change frozen model/runtime identities, enlarge edit scope or
reset any budget. The caller's actual metered model binding owns token/call/time
limits. No additional model calls or tools are authorized by this skill.

The native recipe validates the resulting prompt and retains ties or rolls back
regressions using its declared rule. That internal admission is not independent
promotion. Protected evaluation remains outside this reflection context.

Inputs: declared prompt variable and authorized graph feedback. Output: the
backward criticism or bounded text rewrite requested by the calling stage.
State: none; the graph, RNG, incumbent and budgets remain with the recipe.
Attribution: TextGrad's graph/backward/TGD mechanism; this optional guidance is a
distinct skill-bound recipe mode, not a claim of stochastic parity or benefit.
