# Package provenance

Hebe is the only distribution that owns the `alphahebe` namespace. Its public
prompt runner requires an optimizer resolver; consumers must use the standalone
registry and preserve timeout propagation rather than copying a provider tree.
Hebe records the actual Core content digest from the first use of shared code.

The default installation uses independent first-party wheels. The structural
refactor targets the approved offline combination `652-139-69-structure-mac`.
Follow the [artifact distribution guide](artifact-distribution.md) with its
explicit bundle input; the bundle manifest must match the reviewed promotion in
`artifacts/combination.json`. The canonical `package_combination.py` validator
checks wheel hashes, package ownership and installed contents without resolving
Alpha packages from a public index. Ordinary dependencies are provisioned
separately for the selected profile; see the [installation guide](../../INSTALL.md).
Older combinations remain evidence for their original runs and must not be
substituted for the structural-refactor artifacts. Mac qualification and
Linux/NVIDIA acceptance remain separate.

The base Hebe API does not require Diana. Selecting `diana` declares the provider
dependency, while the reviewed manifest and Hebe's anchor establish its identity.
Source revisions in that manifest must be published and the matching artifacts
accessible in the approved offline bundle. Hosted CI still requires approved
bundle staging on its fresh runner; local validation does not establish that
staging or any registry publication. Current offline consumption needs no
additional first-party repository or package token.

## Verified evaluation

`EvaluationEnvelope` defaults to `provenance_mode="verified"`. The evaluator
checks the imported Diana distribution with `alphacore.identity.measure_package`.
Editable installations must belong to their declared local source. Wheels must
account for every installed package file in their RECORD; missing, extra,
modified or wrongly owned files are rejected.

That consistency check alone does not establish trust. Hebe separately compares
the measured file map with `integrations/diana/provenance-anchor.json`, whose
commit must match `pin.json`. Source installations also require that exact clean
Git revision. Wheel installations use the separately recorded wheel layout and
do not need a `.git` directory. The trust anchor is never taken from the provider
being verified, and a provider cannot authorize itself by claiming a commit.

The configured worker interpreter is probed from the private execution root.
Its Diana trust contract, Hebe implementation and Core digest must match the
invoker. The worker checks its frozen runtime and implementation again before
loading the native runner. Source and wheel installations may have different
source-only documents; both must match their own trusted layouts. Python and
dependency versions may differ across explicit worker environments and are
recorded as the worker's actual identity.

To prepare a reviewed pin update, build a wheel from the selected clean Diana
checkout, then run:

```bash
python scripts/freeze_diana_provenance.py \
  --source /path/to/trusted/alphadiana \
  --wheel /path/to/built/alphadiana-0.1.1-py3-none-any.whl \
  --pin alphahebe/integrations/diana/pin.json \
  --output alphahebe/integrations/diana/provenance-anchor.json
```

The generator verifies every wheel package member against a tracked Git blob,
rejects omitted Python modules and never changes the pin itself. The source path
must be an explicit standalone checkout at the selected clean revision. Review
the pin, generated anchor and approved package combination together, then test
source and clean-wheel execution, drift rejection, old history reading and
explicit replay refusal on changed
identities. Updating a pin is a new runtime identity; existing evidence must not
be relabeled.

## Development snapshots

Set `provenance_mode="source_snapshot"` explicitly for a local development
evaluation. This records the actual source revision, dirty state and package
content digest, and binds the worker to that exact snapshot. Wheel installations
cannot use this mode. This identity is diagnostic evidence, not a verified
release: protected promotion collectors, promotion configuration and model
evaluation reject it. Ordinary verified evaluation remains the default.

Execution and replay identity fields intentionally change when the provenance
contract changes. Historical records remain readable; replay requires the exact
original environment or an explicit new run instead of silently reinterpreting
old evidence.
