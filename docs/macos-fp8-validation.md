# AlphaHebe prompt promotion validation on macOS

On 2026-11-12, the installed Hebe wheel from
`773f320794c3dd830826dfd05e1875477ba93e40` ran a prescribed prompt mutation
on macOS 27.2.1 arm64 with Python 3.13.18. A local oMLX 0.7.4.dev1 endpoint
served [Qwen3.8-27B-FP8 at the verified revision](https://huggingface.co/Qwen/Qwen3.8-27B-FP8/tree/c3a462cc3d38cf351f3b26cbd763469eeb74ef81).
The endpoint setup and speed tests are tracked in
[AlphaCore #24](https://example.invalid/private-reference).

The pilot used the installed `DianaExecutor`, `PromptOptimizationController`,
and run history. The two DirectLLM workers evaluated the same synthetic
question, `What is 12 + 8?`, against the numeric answer 20. The baseline
prompt asked the model to return 0. The candidate asked it to solve the
problem and return the integer answer alone. Both requests used
temperature 0, top-p 1, seed 7, `reasoning_effort=xhigh`, a 768-token cap
and zero retries. The saved run contained two worker execution records,
a baseline score of 0, a candidate score of 1, and a successful promotion.
The mutation was fixed for this test of the execution and promotion path.

Hebe verified the installed Diana wheel from
`b4bb38f1a13f5d70e1b0c4cd1c89b84527de21a2`. It rejected the wheel from
`7728ced8560fac307a4b483cfb241665149b71ad` under its provenance policy.
The focused contract run with the pinned GEPA revision
`0632cdb5dcc052e690eab439e1b4a7e3e9cfe407` recorded 343 passed and 10 skipped
on both Python 3.10.22 and 3.13.18. Skips covered approval-only and optional
Torch integration paths.
