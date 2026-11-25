# Self-HPO 接入进度

## 已实现

- [x] 输入绑定、checkpoint/harness 身份、采样计划及任务隔离校验。
- [x] 单候选 H-step：提案白名单、固定 policy 评测、严格择优与失败传播。
- [x] P-step 公开训练端口和 v2 receipt 证据消费，不向原版训练器添加方法。
- [x] 有界轮次、执行预留、H/P 状态持久化及训练 hard set。
- [x] 构造端口测试和真实 CPU 原生采样示例，均与 GPU 训练验收分开。

## 待完成

- [ ] 原版公开接口支持 OpenCode checkpoint 原生采样和 SWE live-token GRPO。
- [ ] 使用匹配 provider 的环境验证真实 policy 提案与原生训练权重更新。
- [ ] 在原版框架下完成单轮、两轮 H/P smoke 和官方 SWE 任务验证。
- [ ] 候选 Harness 组级 rollout 与 GRPO，跟踪
  [issue #149](https://example.invalid/private-reference)。

当前每轮只提案一个 Harness；任务 rollout 的 `group_size` 不表示候选 Harness 数量。
历史扩展框架的训练结果不作为当前原版接口的验收。
具体函数与上游依赖见 [调用链](self-hpo-harness-pipeline.md)。
