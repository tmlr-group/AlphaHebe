# A bounded comparison of SkillOpt execution recipes

This engineering witness compares the installed `reference` and `steps` recipes
on the same small synthetic arithmetic workload. It runs actual upstream SkillOpt
and real target/reflection requests. An unchanged, rejected or worse proposal is
retained. One fixed-order pair cannot establish general method superiority.

An external coordinator freezes inputs and controls physical calls through a
local proxy. Each optimizer runs in a separate Core-owned child. Only training
and selection tasks enter its request; the coordinator retains external tasks and
invokes a separately installed Diana integer scorer through `-I`. This is an
isolated fixed-code execution experiment, not a security boundary against hostile
optimizer source: both trusted scripts share this user's filesystem. It does not
implement or authorize automatic Hebe source self-replacement.

Use the same independently installed Hebe interpreter for the coordinator and
both children, plus a different independently installed Diana interpreter:

```sh
HEBE_ENV/bin/python -I examples/validation/scenario7/run.py NEW_OUTPUT \
  --scorer-python DIANA_ENV/bin/python \
  --model-receipt MODEL_RECEIPT.json \
  --package-receipt VERIFIED_PACKAGE_RECEIPT.json
```

Add `--execute` for the frozen real run. A new output directory is mandatory;
resume and implicit retries are unsupported. The manifest binds exact scripts,
protocol, installed distribution records, supplied model/package receipts and
actual scorer file. Supplied receipts are provenance inputs, not an attestation
that a mutable external service has loaded those weights. Reserve the local
endpoint before execution and retain its independently collected service receipt.

`protocol.json` defines 28 maximum physical requests and 9,472 maximum requested
output tokens across both modes, including external evaluation. Requests use
zero temperature and explicit `enable_thinking: false`; actual request bodies and
response usage are retained. Each optimizer has 240 seconds plus ten seconds
cleanup. Each external request has 20 seconds and each scorer process 15 seconds;
the total conservative sequential wall bound including server teardown is 845
seconds. No model readiness requests or automatic retries are made. A failure
stops that mode's remaining work and preserves the other fixed mode.

All transport failures, missing responses and non-`stop` completion reasons make
the comparison invalid, even if an upstream fallback reports a numeric score.
Scorer failure aborts the child; a valid incorrect integer remains a measured
zero. Native method artifacts, selected prompt, fresh incumbent/selected holdout
responses, usage and process receipts are retained. No activation or default
recipe change follows automatically from this witness.
