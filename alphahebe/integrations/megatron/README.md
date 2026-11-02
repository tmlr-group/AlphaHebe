# Megatron pretraining

This optional integration owns corpus pretraining and Megatron-to-HuggingFace
checkpoint conversion. It imports neither AlphaApollo nor verl. The exported
HuggingFace model directory is the interface to other model trainers; it does not
replace Diana's sampling, scoring or held-out evaluation.

The native engine contract targets Megatron-LM's `megatron.training` APIs paired
with **megatron-core 0.18.0**. Install the caller-selected compatible native
runtime before training: PyTorch, Megatron-LM training sources and any CUDA,
Transformer Engine or FlashAttention dependencies selected by the architecture.
Installing `megatron-core` alone does not supply the complete training launcher.
The optional automatic bridge converter additionally targets
`megatron-bridge 0.5.0`. HF conversion needs `safetensors`; the packaged HF model
and its round-trip tests need `transformers` as well.

Importing this package, its component ABCs or its entry module requires none of
those native dependencies. Architecture builders defer native model imports;
converter and forward registries load PyTorch definitions. Importing a registry
is not proof that a GPU engine,
distributed checkpoint or converter has run successfully.

## Ownership

| Module | Responsibility |
| --- | --- |
| `main_pretrain.py` | Megatron argument parsing, component selection and native pretrain dispatch |
| `adapters.py` | Bind component instances to Megatron's native provider signatures |
| `base/` | Model, dataset, tokenizer, forward and converter interfaces; fail-loud component registry |
| `archs/` | Args-driven dense GPT, BERT, causal MLP and custom architecture builders |
| `archs/causal_mlp_model.py` | Native Megatron model/layer graph, imported only when built |
| `datasets/` | Real mmap-corpus and mock-corpus providers |
| `forward/` | Causal LM and masked-diffusion forward/loss components |
| `tokenizers/` | Validate Megatron's `--tokenizer-type` inputs before provider construction |
| `converters/` | Qwen2, generic dense decoder, bridge and declarative mapping exports |
| `converters/hf_models/` | The CausalMLP modeling file copied into exported HF checkpoints |
| `converters/examples/` | Packaged mapping/config templates, not default model configurations |
| `converters/parity_check.py` | Independent weight-layout and CausalMLP logit checks |
| `converters/mapping_cli.py` | Executable mapping conversion without re-registering the implementation |

`--arch`, `--dataset` and `--forward` accept registered component
names or `custom:<module>:<Class>`. A custom factory implements the corresponding
ABC from `base`; duplicate registrations with a different factory fail rather
than silently replacing the existing component. Megatron owns tokenizer creation,
so select it through its native `--tokenizer-type` and `--tokenizer-model` flags.

## Native training entry

The caller owns paths, model dimensions, training settings, GPU visibility and
distributed launch configuration. For example, after setting these inputs:

```bash
torchrun --standalone --nproc_per_node="${NPROC:?set the process count}" \
  -m alphahebe.integrations.megatron.main_pretrain \
  --arch gpt --dataset gpt_mmap --forward causal_lm \
  --data-path "${CORPUS_PREFIX:?set the mmap corpus prefix}" \
  --tokenizer-type HuggingFaceTokenizer \
  --tokenizer-model "${TOKENIZER_DIRECTORY:?set the tokenizer directory}" \
  --num-layers "${NUM_LAYERS:?}" --hidden-size "${HIDDEN_SIZE:?}" \
  --num-attention-heads "${NUM_ATTENTION_HEADS:?}" \
  --ffn-hidden-size "${FFN_HIDDEN_SIZE:?}" \
  --seq-length "${SEQUENCE_LENGTH:?}" \
  --max-position-embeddings "${MAX_POSITION_EMBEDDINGS:?}" \
  --micro-batch-size "${MICRO_BATCH_SIZE:?}" \
  --global-batch-size "${GLOBAL_BATCH_SIZE:?}" \
  --train-iters "${TRAIN_ITERS:?}" --save "${CHECKPOINT_DIRECTORY:?}"
```

Megatron supplies the remaining engine defaults and accepts its usual architecture,
parallelism, precision, optimizer and backend flags. Match all architecture
settings to the model you intend to train and export. `--dataset mock` with
`--mock-data` is available for a separately authorized engine smoke. This migration
does not execute training or establish numerical parity for those native kernels.
The inherited `--load-hf` hook is rejected because the bridge/mcore 0.18 load
interface is unsupported. It cannot silently become a from-scratch run or fail
only after model allocation. Megatron retains its native `--load` checkpoint
continuation; HF-to-Megatron warm starts require a separately validated adapter.

## Checkpoint conversion

The canonical API is `converters.get_converter(name).export(...)`. There is no
historical `checkpoint_bridge` forwarding module or `ARCH_REGISTRY` alias in this
new integration. For arbitrary architectures, provide explicit mapping rules and
the matching HF configuration:

```bash
python -m alphahebe.integrations.megatron.converters.mapping_cli \
  --mcore "${CHECKPOINT_DIRECTORY:?}" --out "${HF_OUTPUT_DIRECTORY:?}" \
  --mapping "${MAPPING_JSON:?}" --config "${HF_CONFIG_JSON:?}"
```

The packaged `qwen2_mapping.json` and `qwen2_config.json` templates are accessible
through `importlib.resources.files("alphahebe.integrations.megatron.converters")`
under `examples/`. Copy and adapt them to the actual trained architecture; they
do not infer the training configuration. Converters retain QKV grouping,
normalization, tokenizer and EOS contracts from the migrated implementation.
Tokenizer files must be supplied separately by the caller.

The mapping API accepts dictionaries and string/`PathLike` JSON paths. Explicit
`dtype` or legacy `torch_dtype` controls floating-point export (`float16`,
`bfloat16`, `float32` or `float64`); declarations must agree when both are set.
Absent or null precision retains the BF16 default. Integer and boolean buffers
keep their original dtype and exact values. Unsupported or conflicting precision
is rejected before outputs are created. Saved targets have independent contiguous
storage, including rules that reuse the same native tensor. Mapping export writes weights and the
provided configuration; it does not supply custom HF Python code, tokenizer
assets or proof that an arbitrary architecture loads and generates correctly.

Successful standalone HF export does not certify admission to Hebe's existing
verified SFT/GRPO loader. CausalMLP exports include custom modeling code and
`auto_map`, which that loader rejects. They need a separately validated loading
and rollout adapter; ordinary supported decoder exports retain the existing
full-safetensors checkpoint boundary.

Native training does not accept the source's ignored `--converter` flag. It never
performed an export. Choose a converter explicitly through the API or conversion
CLI after training; selecting a converter is not a claim that a checkpoint was
exported.

The parity CLI requires explicit decoder checkpoint and dimensions, or
`--skip-decoder`; it has no implicit machine-local checkpoint. Its default
CausalMLP HF mirror comes from the installed package rather than repository test
fixtures. A missing/unimportable mirror is reported as a skipped gate and never
counts as passing validation.
