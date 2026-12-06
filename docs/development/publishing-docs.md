# Publish the current manual

## Release preparation and publication

Prepare candidates, review changes, run qualification and privacy audits, and keep
build evidence in the private development repository. Use private branches and
private PRs for this work. The public repository receives only finalized source,
immutable release tags and approved release assets; do not use public candidate
branches or draft preparation PRs.

Before publication, freeze the exact source and dependency pins, inspect every
reachable source object and the actual distributions, verify installation, and
record the tested scope. Preserve runtime resources, licenses, attribution and
historical private approvals. A new public record must identify its own measured
artifacts; do not relabel historical evidence.

Publish the frozen source through its authorized final publication route and
create the formal release at the exact tested commit. Read back the release,
tag target and asset hashes. Verify completed downloads or the hosting
service's stored-object SHA-256 against the frozen local artifacts. A date-based tag may identify a frozen
combination while retaining the existing Python distribution versions; document
those versions and never overwrite an existing release or package asset.

Delete corresponding public preparation branches only after their release
commits remain reachable through verified permanent tags and the release assets
are complete. Close superseded public preparation PRs. Keep default branches,
existing release tags and assets. If a branch has advanced, recheck its new head
before deletion. Repairs and subsequent release preparation return to a private
branch and PR; publication failure does not justify preparing changes publicly.

Publish an explicit current-version documentation set rather than copying the
development repository's entire documentation directory. The public manual owns
installation, use, interfaces, current architecture and generic contribution
guidance. Internal plans, experiment handoffs, raw validation logs and old design
narratives have been removed from the current tree and remain retrievable through
private Git history; a public archive is not a privacy boundary.

Write public documentation in English. Describe current behavior, prerequisites
and limits directly; remove issue/PR numbers, tracker links, internal handoffs
and patch-by-patch narratives. General contribution workflows may explain how to
report or review changes without referencing a particular development ticket.

## Review the three surfaces

1. Review the documentation selected for the public Git tree, including root
   guides, developer instructions and package README files.
2. Inspect the actual source distribution. It must include the current manual,
   source launchers and their required source assets, and exclude private evidence
   and internal package profiles.
3. Inspect the actual wheel, including package README files and metadata, not just
   `docs/`. Verify all runtime resources and third-party license material remain.

Run link and command-target checks against the selected tree. Test appropriate
code/configuration snippets and distinguish a structural recipe from a qualified
runtime setting. Do not repair a missing executable by pointing a guide at a
definition-only test fixture. Missing public dependencies must be stated rather
than hidden behind rewritten URLs.

## Retain machine and runtime contracts

Runtime skills and Pi/OpenCode proposal API documents are consumed by code and
bound by content identity. They are not ordinary prose to summarize or delete.
Retain their exact bytes, together with licenses, NOTICE and attribution.
Build from canonical Git bytes: use `git -c core.autocrlf=false archive <revision>`
when preparing a clean source input. Checkout/archive newline conversion must not
change the runtime resource hashes in a wheel or source distribution.
Developer instructions under `.agents`, `AGENTS.md` and `SKILLS.md` remain, with
private case-study references expressed as general examples.

## Dependency and evidence readiness

A public release needs its own verified, publicly retrievable provider combination.
Do not rename repository URLs in historical manifests or mutate evidence while
retaining old hashes. Summaries may state tested versions, platforms, scope and
limitations without publishing machine paths, raw outputs or internal handoffs.

Documentation selection and artifact inspection do not scan every historical Git
object or qualify runtime dependencies. The release owner must separately verify
history privacy and artifact availability before publishing the complete project.
