# Issue #38：Jiang 的 Pi Meta-Harness pipeline

本文说明 Issue #38 中 Meta-Harness 的运行链路、各组件职责，以及截至现有运行证据的完成情况。它区分已验证的单条 acceptance、未完成的 smoke / formal matrix 和尚未验证的改动。

**证据截止时间：** 2026-10-16 09:11 UTC（监控快照）；本文整理于 2026-10-17。实现配置快照来自本地开发分支 `codex/jiang-meta-matrix`，提交 `22790e4903236f72cb65a55c8ad11fc3f28fe7cd`；本次文档分支只发布说明，不包含该实现分支。thinking 80k 探针所用 Diana 修复仍在独立工作树，尚未更新正式 gitlink 或发布。

## Pipeline

```mermaid
flowchart TD
    A[冻结的实验配置与运行身份] --> B[Hebe matrix scheduler]
    B --> C[Hebe 现有 Meta-Harness optimizer]
    C --> D[提案 proposer：structured_chat]
    D -->|受限公开反馈 + 候选源码契约| C
    C --> E[写入隔离 workspace 的 candidate.ts]
    E --> F[Diana Pi harness / 固定 Pi 镜像]
    F -->|工具调用| G[Qwen vLLM：固定权重服务]
    G --> F
    F --> H[EvoX 官方 evaluator]
    H -->|分数、有效性和白名单反馈| C
    C -->|迭代预算用尽后冻结源码| I[Promotion controller]
    I -->|baseline 与 candidate 各 3 次独立 rollout| F
    I -->|现有 gate 结果| J[Hebe run ledger / report]
    H --> J
```

Hebe 负责优化循环、候选源码版本、搜索预算、晋级判断和运行记录；Diana 提供 Pi agent 执行与 evaluator 调用；Pi 的 `candidate.ts` 是允许优化的程序入口；EvoX 仓库里的官方 evaluator 执行题目并给出结果。Qwen 服务提供模型生成能力。目标 agent 和 proposer 是两个不同调用角色，虽然本实验使用同一固定 Qwen 服务。

### Search：生成并筛选候选

1. Scheduler 从冻结配置展开独立 run、源码 workspace、输出目录和 run identity。默认串行执行，run 之间不共享可变候选源码。
2. Hebe 调用现有 Meta-Harness 循环，让 Pi 在隔离容器里针对 `candidate.ts` 工作。Pi 工具调用由 Diana 执行；候选代码通过 EvoX 官方 evaluator 评分。
3. Hebe 将经过白名单投影的公开反馈交给 `structured_chat` proposer。反馈用于下一次代码提案；protected promotion 结果、原始 evaluator traceback 和任意私有 scorer metadata 不进入 proposer。
4. Hebe 校验提案结构、源码范围、语法和候选 digest，再开始下一轮。相同候选不会重复评测。Search 的最终候选会冻结，之后不再修改。

当前正式 EvoX 计划是 3 个独立 run；每个 run 最多 20 轮、21 个 search trial。Search 只在 `circle_packing` 上优化。获批的 smoke 预算是两轮、最多三个 search trial，用来验收流程，不算正式覆盖。

### Promotion：独立比较与晋级判断

Search 结束后，Hebe controller 在 `third_autocorr_ineq` 上分别对原始 baseline 和冻结 candidate 做三次独立 target rollout，再用现有 gate 比较结果。Promotion 不启动 proposer，也不把其反馈送回 Search。该设置报告为 **cross-task transfer**，不是在第三题上继续优化。EvoX 的官方评分方向是优化 C3 并最大化 `combined_score`；报告同时保留 evaluator 原始指标和解释后的结果。

Pi/Diana 负责执行受限程序和连接官方 evaluator；Hebe 负责决定何时进入 promotion、如何比较以及是否晋级。模型有输出、程序能运行、evaluator 判为有效和性能有所提升是不同结论，报告必须分别记录。

## 当前证据与状态

| 阶段 | 已观察到的证据 | 状态 |
|---|---|---|
| 固定模型与 Pi 运行环境 | Qwen 固定快照、vLLM、Pi 容器、模型端点和官方 evaluator 均有独立验收记录；当前 thinking 探针使用隔离的 Diana 修复和候选镜像。 | 环境验收已有记录；thinking 修复尚未纳入正式 pin。 |
| no-thinking 单条 acceptance | `final-source-20261015` 的 target/proposer acceptance 通过：1 次 target rollout、2 次 proposer 响应，target score 为 `1.2438370371`。 | 单条链路验收通过；不能据此宣称 smoke matrix 完成或结果提升。 |
| no-thinking EvoX smoke | 后续 matrix 记录为 `KeyboardInterrupt` / `unknown`，运行约 1,808 秒后停止。 | 不完整；Promotion 和 smoke 完成条件没有通过证据。 |
| thinking 80k 探针 | 已确认 thinking 生效。5 个 provider 请求中 4 个完整返回，已完成响应报告 34,891 个 completion tokens；第 5 个请求结果及用量不确定。Pi 在最终源码交付前因 Diana bridge 原始 JSON 事件流达到 8 MiB 捕获上限而退出。 | 探针失败；官方 evaluator 调用数为 0。证据不支持“80k token 预算耗尽”，也不支持模型结果已完成。Pi bridge 修复及受限重试待完成。 |
| 正式 EvoX matrix | 最新快照显示 run 1 为 `unknown`，失败类型 `RuntimeError`，运行约 8,271 秒；run 2、3 仅 `prepared`。 | 0/3 完成；保留原始失败证据，不计作正式结果。 |
| ALE | ALE CPU 配额权限仍受阻；重复编号是否为 evaluator seed 的协议也未确认。 | Hold。不能把重复编号当作 seed 已生效。 |
| 实际提升 | 尚无已完成的正式 EvoX 三 run 结果。 | 未测得；不声称提升。 |

no-thinking acceptance 证明了某次 target 到 proposer 的单条交互可完成，但当前保存的 matrix 记录没有证明完整 EvoX Search、三加三次独立 Promotion 或正式覆盖完成。80k thinking 探针的中断发生在 Pi/Diana 事件捕获层；它没有抵达官方评分阶段。

## 下一步

1. 修复 Diana Pi bridge：增量读取原生 Pi 事件，只保留运行所需的终态和工具元数据，并将诊断日志与事件流分别限额。保留思考文本的私密性，不能把原始 thinking 写入公开反馈。
2. 先做 CPU 测试和候选镜像验收，确认长 thinking 事件不会触发原始流上限，且完整最终源码仍可提取。
3. 在新输出目录做一次用户已授权的 80k thinking target-only 探针；不重发此前结果不确定的第 5 次请求。要求 Pi 完整返回源码、源码检查通过并进入一次官方 evaluator 评分，再报告实际 token、时长和结果。
4. 依据验收结果更新 thinking 与 no-thinking 的配置决策，再恢复正式 EvoX 的可复现运行与完整结果核对。正式完成前不声称 matrix 已通过或有性能提升。
5. ALE 保持 hold，直到 CPU 配额权限和 seed 定义都解除。

所有进展应引用已有 run identity 和原始证据。结果未知时先对账；不自动重发调用，不把基础设施失败算作算法结果，也不把空计划、fixture 或单条 acceptance 算作正式实验。
