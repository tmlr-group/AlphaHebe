# GEPA configuration

GEPA 正式优化配置，默认十轮；需要快速链路检查时再降为两轮。路径、模型服务和 benchmark 参数由运行者填写。

```yaml
schema: alphahebe.baseline-experiment.v1
run_id: pi-qwen-gepa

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
  name: Qwen/Qwen3.6-35B-A3B
  api_base_env: MODEL_BASE_URL
  api_key_env: MODEL_API_KEY

proposer:
  model: Qwen/Qwen3.6-35B-A3B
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

运行十轮优化，保存每轮 prompt、真实任务评测、验证/反思记录、selected artifact 和最终独立比较。

DSH 只替换执行字段：

```yaml
harness:
  name: deepseek_harness
  config:
    runtime: process
    dsh_python: /absolute/path/to/deepseek-env/bin/python
    process_root: /absolute/path/to/process-root
```
