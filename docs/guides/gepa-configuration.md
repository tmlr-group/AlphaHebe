# GEPA configuration

GEPA 通用配置结构示例，使用 Qwen3.8-27B，展示十轮请求的写法；需要快速链路检查时可降为两轮。路径、模型服务和 benchmark 参数由运行者填写。

#38 / #39 的正式实验请使用 [harness optimization 运行说明](../../examples/text_opt_methods/harness_optimization/README.md)及其逐任务 YAML：这些模板请求二十轮优化，并规定各自的预算、运行时和评估设置。不要将本页的通用 process 示例当作正式实验预设。实际完成轮数受评估次数和预算限制，须以运行记录为准。

```yaml
schema: alphahebe.baseline-experiment.v1
run_id: pi-qwen3-8-27b-gepa-example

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

model:
  name: Qwen/Qwen3.8-27B
  api_base_env: MODEL_BASE_URL
  api_key_env: MODEL_API_KEY

proposer:
  model: Qwen/Qwen3.8-27B
  api_base_env: PROPOSER_BASE_URL
  api_key_env: PROPOSER_API_KEY
  max_tokens: 8192
  request_timeout_s: 600

benchmark:
  name: <benchmark-name>
  config:
    <frozen benchmark parameters>: <value>
  timeout_seconds: 7200
  num_samples: 1
  train_problem_ids: [<train-id>]
  heldout_problem_ids: [<heldout-id>]

algorithm:
  name: gepa
  optimizer:
    steps: 10
    budget:
      task_calls: 12
      verify_calls: 12
      reflection_calls: 8
      wall_time_s: 86400
      max_tokens: 8192
    engine:
      objective: >-
        Improve the prompt without embedding problem-specific answers.

max_trials: 11
```

请求十轮优化，保存每轮 prompt、真实任务评测、验证/反思记录、selected artifact 和最终独立比较。

DSH 只替换执行字段：

```yaml
harness:
  name: deepseek_harness
  config:
    runtime: process
    dsh_python: /absolute/path/to/deepseek-env/bin/python
    process_root: /absolute/path/to/process-root
```
