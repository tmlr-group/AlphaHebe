# Meta-Harness configuration

Meta-Harness 通用配置结构示例，使用 Qwen3.8-27B，展示十轮请求的写法；需要快速链路检查时可降为两轮。路径、模型服务和 benchmark 参数由运行者填写。

#38 / #39 的正式实验请使用 [harness optimization 运行说明](../../examples/text_opt_methods/harness_optimization/README.md)及其逐任务 YAML：这些模板请求二十轮优化，并规定各自的预算、运行时和评估设置。不要将本页的通用 process 示例当作正式实验预设。实际完成轮数受评估次数和预算限制，须以运行记录为准。

```yaml
schema: alphahebe.baseline-experiment.v1
run_id: pi-qwen3-8-27b-meta-example

harness:
  name: pi                         # DSH 改为 deepseek_harness
  config:
    runtime: process
    pi_bin: /absolute/path/to/pi/node_modules/.bin/pi
    process_root: /absolute/path/to/process-root
    timeout: 3600
    max_tokens: 32768
    system_prompt: >-
      Solve the task and return only the final answer.
  source:
    workspace: /absolute/path/to/clean-candidate-workspace
    entrypoint: candidate.ts

model:
  name: Qwen/Qwen3.8-27B
  api_base_env: MODEL_BASE_URL
  api_key_env: MODEL_API_KEY

proposer:
  model: Qwen/Qwen3.8-27B
  api_base_env: PROPOSER_BASE_URL
  api_key_env: PROPOSER_API_KEY
  timeout_seconds: 900

benchmark:
  name: <benchmark-name>
  config:
    <frozen benchmark parameters>: <value>
  timeout_seconds: 7200
  num_samples: 1
  train_problem_ids: [<train-id>]
  heldout_problem_ids: [<heldout-id>]

algorithm:
  name: meta_harness
  optimizer:
    iterations: 10
    objective: >-
      Improve the allowlisted candidate source while keeping model, runtime,
      tools and benchmark contract unchanged. Do not embed answers.

max_trials: 11                 # baseline + ten candidate rounds
```

保存实际完成轮次的 proposal、父版本、源码 diff、语法/allowlist 检查、candidate 评测和最终 decision。candidate workspace 必须是独立 clean Git workspace。

DSH 只替换执行字段：

```yaml
harness:
  name: deepseek_harness
  config:
    runtime: process
    dsh_python: /absolute/path/to/deepseek-env/bin/python
    process_root: /absolute/path/to/process-root
```
