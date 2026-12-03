# Issue 151 best-solution rerun

This separate campaign retains the historical Qwen / Pi 1.5.0 comparison
runtime and method implementations. It does not replace those components with
the newer issue 233 Codex proposer or its 100-solve math protocol. Its historical
wheel, package identities, images and source files must be frozen in
`campaign.json` before execution. Never modify the original environment.

| Cohort | Tasks | Methods | Seeds | Cells |
| --- | ---: | --- | --- | ---: |
| Pi math | 3 | Fixed Pi, GEPA, Meta-Harness, AFlow, SkillOpt, TextGrad | 0, 1, 2 | 54 |
| Apollo tools + Pi math | 3 | Same six methods | 0, 1, 2 | 54 |
| Pi ALE Lite | 10 | GEPA, Meta-Harness | 0 | 20 |
| Apollo tools + Pi ALE Lite | 10 | GEPA, Meta-Harness | 0 | 20 |

Math retains 18 logical solves: initial three plus five updates with three
solves each. Fixed Pi receives 18 continuous solves. ALE uses 30 logical
solves: initial three plus nine updates with three solves each. A proposal is
at most one candidate per update. Method-native parent selection is retained.

Each new block starts from the run-wide best valid solution and public feedback.
Inherited evidence is context, never a newly scored solve. A worse or missing
submission cannot overwrite that incumbent. `start.json` freezes each block's
input before dispatch, including on resume. Independent cells/seeds start fresh.

Math uses 16 tools / 18 assistant turns. ALE uses 32 tools / 33 assistant turns,
including the Apollo MCP server's separate admission limit. Both use 600-second
Bash limits and no additional solve-wide wall deadline. The full official ALE
50 public cases select the source; final private evaluation judges that exact
source and never enters proposer feedback. The official C++20 / 202301 judge,
task resource limits and source-size limits are retained.

Solver and proposer output retries allow ten extra attempts. Every attempt is
retained separately from the logical solve count. An exhausted solver slot
remains visibly unscored and subsequent slots continue from the incumbent.
Unexpected proposer exhaustion stops the affected cell for diagnosis, without
inventing a harness or changing its parent history. The host supervisor resumes
safe unfinished cells with bounded backoff and leaves repeated failures visible.

Run the supervisor in one host-owned systemd service. It validates the 108+40
manifest, starts every cell, records per-cell logs/status and verifies completion
independently. The two-slot ALE judge semaphore bounds CPU judging; it does not
serialize the 148 solver lanes. Preserve other campaigns and old result trees.

The campaign root must include `SKILL.md`, the lifecycle execution and setting
references, human scope, all effective settings, credentials by protected file
reference, source hashes and the pinned legacy Python environment. No credentials
belong in the Git checkout or published manifest.
