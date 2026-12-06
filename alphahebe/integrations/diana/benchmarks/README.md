# ALE container release

The `pool_cleanup(run_directory)` context manager wraps both upstream ALE reusable
pools at the scoring boundary. It does not change programs, scores, cases, model calls, pool sizes or
container resource limits. ALE-Bench remains pinned to its current upstream HEAD
`8ba16e6baf743aa8736516c45d1c52afdbd4de99` (checked 2026-12-06).

Import `pool_cleanup` and `reap_registered_pools` from
`alphahebe.integrations.diana.benchmarks.ale_pool_cleanup`. Use
`pending_pool_count(run_directory)` to keep the owner alive until release is
confirmed. `reap_legacy_pools(private_podman_wrapper, receipts_directory)` handles
older pools in an explicitly owned private store. These are optional ALE
scoring adapters; importing them does not load ALE-Bench, Docker or Diana.

- Every pool container gets an `ale-pools/<container-id>.json` ownership record
  after CREATE and before START, recording the local daemon endpoint and owner
  PID plus start time. Failed START and partial pool initialization roll back
  already-created containers and close the pool client, preserving the original
  initialization exception.
- Release tries DELETE plus an independent absence check up to three times.
  Errors after actual removal count as released only after inspect returns 404.
  Remaining/unknown containers produce a warning and a durable pending record.
  One failed deletion does not prevent releasing the rest of the pool.
- The existing host supervisor retries pending releases every cleanup cycle
  at the cadence selected by its caller, including records pointing at the
  default daemon, and releases registered pools whose original owner has died. Live, non-pending pools are
  preserved. PID reuse does not revive a dead owner.
- Unregistered default-store containers are never swept. Historical containers
  predating ownership records require an explicit ownership audit and scoped
  cleanup. The existing private store fallback still reaps legacy pools whose temporary mount sources are gone.

Install the matching Hebe wheel in the scorer and supervisor environments before
starting them. The cleanup module and shared process helpers ship in the package;
do not copy helper Python files beside a task script. Freeze the wheel identity
with the task's runtime qualification. Keep the supervisor alive until registered
releases finish. If a daemon is unavailable, preserve `ale-pools/*.json`, restore the endpoint and let the same supervisor
retry; do not remove records to make an audit look clean.

Upgrades require a safe deployment transition. Installing a new wheel does not patch
already-imported classes or frozen source in running workers. Existing attempts
remain in their original runtime; merging and deploying are separate actions.
