# Text optimization experiments

Only two experiment families are distributed:

| Directory | Experiments |
| --- | --- |
| [ale_bench](ale_bench/) | ALE-Bench harness optimization, including matched comparison #142 |
| [skydiscover_math_optimization](skydiscover_math_optimization/) | Circle packing, C3 autocorrelation inequality and C6 sum-difference optimization; shared family runners include matched comparison #151 |

Each family owns its launchers, method recipes, immutable harness seeds and protocol documentation. Install the selected Hebe/Core/Diana wheels and supply the explicit upstream assets, images, endpoints and credentials before live execution. `--help` does not dispatch an experiment. Source examples remain separate from the installed product.

Model training, stand-alone AHC027, integer reasoning, GSM8K, arithmetic and marker demonstrations are retired from this example tree. Constructed regression fixtures live under `tests/fixtures` and are excluded from distributions. Existing historical receipts and implementation identities are not rewritten.
