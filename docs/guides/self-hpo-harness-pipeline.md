> Historical example commands: the Python/YAML example runners in this guide are retired. Use the [current shell launcher guide](quickstart.md) for new runs; historical commands require the [original source](https://example.invalid/private-reference).

# Self-HPO harness 更新与方法层 pipeline

## 边界与当前状态

Self-HPO 方法层直接使用原版 Hebe，既有框架、后端、注册入口和 provider pin 保持上游内容。
之前修改过的 verl、Diana/SWE、token capture 和注册入口已从本分支剥离并备份。
已在 Self-HPO 层接好原版采样、训练结果和证据读取接口；OpenCode/SWE/GRPO
检查在 H1 原版采样准入处被拒绝，真实训练仍待上游支持。

## Harness 如何更新

- `ModelHarnessConfig` 使用原版 Hebe 的不可变配置类型；配置通过 digest 区分。
- H-step 固定 policy 和采样计划，先调用 sampler 测量原 harness，再调用 proposer。
- proposer 只能修改 `mutable_fields`；诊断实验只开放过 `system_prompt`，每轮一个候选。
- 同计划评测候选，均分严格提高才采用；相同配置复用基线，平分或无效终态保留原配置。
- P-step 的 rollout 使用选中 harness，GRPO 更新 policy 权重；四条 rollout 共享同一 harness。

## 当前调用链

```text
显式导入 SelfHPOOptimizer（不修改全局注册入口）
  -> __post_init__ / prepare_inputs / verify_sampling
SelfHPORunner.run
  -> SelfHPOOptimizer.h_step
       -> DianaHarnessSampler.sample(parent)
            -> harness.bind / harness.envelope
            -> 原版 DianaTrainingSampler.sample(payload, plan, algorithm="grpo")
       -> proposer.propose(current checkpoint, allowed fields, training feedback)
       -> sampler.sample(candidate)
       -> HarnessSearchResult.selected
  -> SelfHPOOptimizer.p_step
       -> 原版 VerlTrainingBackend.train（ModelTrainer 公共端口）
       -> 原版 ModelTrainingResult.verify
  -> Self-HPO runtime.read_training_batches(request, result, trainer_identity)
       -> 原版 ModelTrainingResult.resolve
       -> 核对 training-receipt.v2、公开 envelope/harness、retained_files
       -> native/result.json / sampling/step-N/{identity,batch}.json
       -> 验证每步 policy、任务、采样计划和摘要
  -> HardTaskHistory.observe -> RunRepository 提交方法状态
  -> 新 checkpoint + 选中 harness + hard set 进入下一轮
```

| 方法职责 | 新增代码位置 |
| --- | --- |
| 输入绑定与 H/P 执行 | `alphahebe/optimization/methods/model/self_hpo/optimizer.py::SelfHPOOptimizer` |
| Harness 选择 | 同文件 `HarnessSearchResult.selected` |
| 轮次与持久化 | `alphahebe/optimization/methods/model/self_hpo/rounds.py::SelfHPORunner.run/_commit` |
| 训练 hard set | 同文件 `HardTaskHistory.observe` |
| 原版采样适配 | `alphahebe/integrations/diana/training/self_hpo.py::DianaHarnessSampler.sample` |
| 原版训练证据适配 | `alphahebe/optimization/methods/model/self_hpo/runtime.py::read_training_batches` |
| 原版接口 CPU 采样验证 | `examples/model_opt_methods/verify_self_hpo.py` |

runner 不再要求训练器增加 `training_batches` 方法，仅调用原版公开接口。
Hard set 只观察真实 P-step 训练证据，排除曾成功的任务，未知结果不当作失败。

## 需要上游提供的能力（本分支不修改）

| 原版限制及位置 | 上游验收条件 |
| --- | --- |
| `integrations/diana/training/batch_sampling.py::DianaTrainingSampler.sample` 明确拒绝 OpenCode 的 GRPO checkpoint 采样 | 为固定 policy 的 H-step 提供公开、可验证的原生采样入口；保留完整独立分组、token、log-probability 和评分身份 |
| `integrations/diana/models/opencode.py::validate_task` 拒绝 sandbox；`training/rollout.py::register_live_opencode` 未向 episode 转交 sandbox | OpenCode 直接复用 Diana 的 SWE sandbox/session 及 Podman 生命周期，保留任务隔离和官方 scorer |
| `backends/verl/runtime/jobs.py::VerlTrainingBackend.validate_request` 限定 GRPO harness；`training/sampling.py::sample_with_diana` 的自定义绑定仅支持 RewardFlow | 为 GRPO 提供公开 live-token 插件契约，或直接补齐内置 OpenCode/SWE 路径；不得改用另一算法冒充 GRPO |

上游还需在同一路径验证 Qwen3.5-9B / Transformers 5.9.0 / vLLM 0.24.0
的配置与原生概率一致性，并保证失败时保留终态证据及清理所属资源。
仅有普通 OpenCode/SWE 评测能力不代表具备 GRPO 原生训练接口。
本轮未修改 provider、pin、anchor、原版配置或评分规则，也未发布上游 issue。

上游提供已发布、匹配且经授权采用的版本后，依次验收：单 case 原生采样 → 一次真实
GRPO 权重更新与 receipt 读取 → 单轮 H/P → 两轮 H/P。各阶段检查原生 token/log-probability、
policy/harness 传递、RunRepository 状态以及所属资源清理；失败不自动重放。

候选 Harness 组级 rollout/RL 跟踪
[issue #149](https://example.invalid/private-reference)。
当前每轮只提案一个 Harness；任务 rollout 的 `group_size` 不表示候选 Harness 数量。
方法单元测试和 CPU 采样示例不替代真实 OpenCode/SWE 训练验收。
