> Historical example commands: the Python/YAML example runners in this guide are retired. Use the [current shell launcher guide](../../../../../docs/guides/quickstart.md) for new runs; historical commands require the [original source](https://example.invalid/private-reference).

# Self-HPO 方法层

本方法直接使用原版 Hebe 的模型 artifact、采样/训练数据类型与 RunRepository，
不修改全局方法入口、已有后端、Diana 适配器或依赖 pin。

通过显式导入使用，不修改全局方法解析入口：

```python
from alphahebe.optimization.methods.model.self_hpo import SelfHPOOptimizer, SelfHPORunner
```

## 当前实现

- `optimizer.py`：checkpoint/任务隔离绑定、native batch 校验、H-step 提案与严格择优、P-step 结果认证。
- `rounds.py`：执行预留、H/P 状态持久化、训练 hard set 和下一轮 policy/harness 传递。
- [Diana 采样适配](../../../../integrations/diana/training/self_hpo.py)中的 `DianaHarnessSampler`：调用原版 `DianaTrainingSampler.sample`，按公开能力接受或拒绝请求。
- `runtime.py::read_training_batches`：从原版 `ModelTrainingResult` 及 v2 receipt 读取每步训练 batch。
- `tests/unit/model_opt_methods/`：以明确标记的构造端口检查上述方法语义，不代表真实训练验收。
- `examples/model_opt_methods/verify_self_hpo.py`：调用既有 Diana CPU 采样接口，验证输入绑定及原生概率，不做训练。

```text
SelfHPOOptimizer -> prepare_inputs / verify_sampling
SelfHPORunner.run
  -> h_step -> sampler.sample(parent) -> proposer.propose
            -> sampler.sample(candidate) -> HarnessSearchResult.selected
  -> p_step -> trainer.train -> ModelTrainingResult.verify
  -> read_training_batches(request, result, trainer_identity=trainer.public_identity)
  -> HardTaskHistory.observe -> 提交状态
  -> 新 checkpoint + 选中 harness + hard set
```

proposer、sampler 和 trainer 是调用方显式注入的可信端口。trainer 只需原版
`ModelTrainer.train/public_identity`；不要求 `training_batches` 额外方法。
证据读取器核对 receipt、结果及训练器公开身份，检查每步 native result/identity/batch
的文件摘要、采样计划及 policy 链。仅支持已完成的 GRPO/v2 receipt，缺失证据直接拒绝，
不重新采样或用 H-step 数据代替训练观察。

## 验证范围与后续能力

每轮 H-step 生成一个候选；P-step 固定选中的 Harness，在同一任务的多条轨迹上做 GRPO。
候选 Harness 组级 rollout/RL 尚未实现，见
[issue #149](https://example.invalid/private-reference)。

方法测试使用构造端口验证算法边界和持久化，不代表真实模型训练。
`examples/model_opt_methods/verify_self_hpo.py` 使用真实 CPU 模型及 Diana 原生采样，
核对 token/log-probability 和评分，不执行权重更新。运行环境按 `INSTALL.md`
选择当前 checkout 匹配的 Core/Diana wheel；旧 provider 不会被自动接受。

原版 OpenCode 的 checkpoint 采样只开放 SFT，live 训练适配器仍拒绝 SWE sandbox。
本方法保留这些准入限制，OpenCode/SWE 的真实 GRPO、单轮和两轮 smoke 尚未验收。
先前使用框架扩展的实验不作为当前版本的训练证据。
