# AlphaHebe 跨机器 smoke test 清单与指引（process 模式）

> Historical profile: this checklist records the PR #15 / PR #21 process-validation setup and its original pins. Its branch, submodule and installation instructions are not the current package setup. Use the [installation guide](../guides/installation.md) and [native harness guide](../guides/native-harness.md) for current provisioning; retain the original validation scope and results below.

适用目标：Qwen3.6-35B-A3B × Pi / DeepSeek-Harness × ALE-Bench / EvoX / HLE-Verified。
基准代码：AlphaHebe PR #15，commit `9befb120059322efe1c93b50ecd2c829d6d7fada`。
本版使用该基准上的无容器最小补丁：Hebe 分支 `feat/unified-baseline`（PR15），Diana 分支 `release`。交付时以 Hebe 的 `alphadiana` gitlink 和 `alphahebe/integrations/diana/pin.json` 为版本权威；Diana 必须先发布，Hebe 才能发布可获取的 pin。Pi / DeepSeek-Harness 使用显式 `runtime: process`，直接运行宿主 CLI/SDK；benchmark 评分器的容器需求另行检查。
本文件的两步/两轮预算是交付后的验证要求；本聊天当前一阶段训练和算术 fixture 结果不能勾选本清单。本文件是执行清单，不是“所有组合已通过”的声明。每位合作者必须在自己的机器上保存实际运行证据。

## 1. 先统一验收口径

- 共 **22 项受支持的功能 smoke**；HLE 的 GEPA、Meta-Harness、SFT、GRPO 共 8 项为 **N/A**，不允许使用 protected HLE 做优化或训练。
- GRPO 配置明确使用 `training.max_rollout_logprob_error: 1.0`。保留实际最大误差、使用阈值和 `hebe/strict_rollout_logprob_check_passed`；通过 1.0 不代表通过 0.05。
- 不强求答案正确或分数提升。WA、CE、TLE、有效零分、`retained` / `no_change` 可以是合格的功能结果，但必须由真实执行及原始 verifier 产生。未完成提案、缺失最终回答、评测异常或没有真实训练更新不能算通过。
- 独立在相同 baseline 上启动各算法；不要把 SFT 结果作为 GRPO/GEPA 的起点，除非另立实验。
- GPU 数量是显式记录的测试条件。**35B GRPO 已验证的是四卡 FP32 profile，不是两卡保证。** 使用四卡时标记“四卡功能通过”，两卡目标仍需单独验证。
- 本轮统一使用 **2 steps / 2 轮**、少量冻结任务验证完整链路，标记 `functional_smoke`；各方法的具体配置见下表。它不能替代原配方的完整 benchmark 验收；最终配置和实际完成步数必须保存，不能静默缩减为 1 step。
- CI 不作为验收前提；相关自测、真实运行和证据必须通过。跳过项和未运行检查需要明确说明。

| 方法 | 本轮统一预算 | 需要观察的现象 |
|---|---|---|
| none（含 HLE final audit） | 没有优化 step；从相同 baseline 做 **2 次独立评估**，使用不同 run_id / 全新 output | 两次都完成真实 harness 执行和原始评分，分别保存结果；不更新权重、不优化 HLE |
| GEPA | `algorithm.optimizer.steps: 2` | 完成两轮优化尝试；至少一个新 prompt 被真实评测，搜索记录和独立最终比较完整 |
| Meta-Harness | `algorithm.optimizer.iterations: 2` | 保存两轮提案/校验记录；至少一个合法源码候选真实加载并评测，独立最终比较完成 |
| SFT | `training.total_steps: 2` | 完成两个真实训练 step，保存每步 loss / grad；参数发生变化，最终候选导出、独立重载和评测完成 |
| GRPO | `training.total_steps: 2` | 两轮都重新采样并执行训练；第二轮使用第一轮更新后的权重，逐轮检查 logprob 误差，保存更新和最终评测证据 |

两步预算不改变冻结题目、train/heldout 划分、group_size、micro batch、精度或数值阈值。`max_trials` 是搜索评测次数预算，不等于训练 steps，不能统一改成 2：Meta-Harness 至少要容纳 baseline 加两轮候选（3 次）；GEPA 也需保留足够的 task / verify / reflection 预算以完成两轮。若实际只完成一轮，按实际记录失败阶段，不能勾选两步验收通过。

## 2. 每台机器重新执行的清单

不要因为另一台机器已通过，就勾选本机结果。下面的“模板”是起点，包含需替换的路径和任务占位值；原模板的镜像设置按第 4 节改为 process 配置。

| 完成 | ID | Benchmark | Harness | 算法 | 配置起点 |
|---|---|---|---|---|---|
| [ ] | A01 | ALE | Pi | none | `pi_qwen_none_ale.yaml` |
| [ ] | A02 | ALE | Pi | GEPA | `pi_qwen_gepa_ale.yaml` |
| [ ] | A03 | ALE | Pi | Meta-Harness | `pi_qwen_meta_harness_ale.yaml` |
| [ ] | A04 | ALE | Pi | SFT | `pi_qwen_sft_ale.yaml` |
| [ ] | A05 | ALE | Pi | GRPO | `pi_qwen_grpo_ale.yaml` |
| [ ] | A06 | HLE-Verified | Pi | none | `pi_qwen_none_hle_verified.yaml` |
| [ ] | B01 | ALE | DeepSeek | none | `deepseek_qwen_none_ale.yaml` |
| [ ] | B02 | ALE | DeepSeek | GEPA | 从 Pi GEPA ALE 模板派生，绑定 DeepSeek process 配置 |
| [ ] | B03 | ALE | DeepSeek | Meta-Harness | 从 Meta ALE 模板派生，验证 DeepSeek extension ABI |
| [ ] | B04 | ALE | DeepSeek | SFT | `deepseek_qwen_sft_ale.yaml` |
| [ ] | B05 | ALE | DeepSeek | GRPO | `deepseek_qwen_grpo_ale.yaml` |
| [ ] | B06 | HLE-Verified | DeepSeek | none | 从 HLE Pi 模板派生，绑定 DeepSeek process 配置 |
| [ ] | C01 | EvoX | Pi | none | 从 none 模板派生，替换整个 benchmark 配置 |
| [ ] | C02 | EvoX | Pi | GEPA | `pi_qwen_gepa_evox.yaml` |
| [ ] | C03 | EvoX | Pi | Meta-Harness | 从 Meta 模板派生，替换 benchmark / objective |
| [ ] | C04 | EvoX | Pi | SFT | 从 SFT 模板派生，使用 disjoint train/heldout 题目 |
| [ ] | C05 | EvoX | Pi | GRPO | 从 GRPO 模板派生，使用 disjoint train/heldout 题目 |
| [ ] | D01 | EvoX | DeepSeek | none | 从 DeepSeek none 模板派生，替换 benchmark |
| [ ] | D02 | EvoX | DeepSeek | GEPA | 从 EvoX GEPA 模板派生，绑定 DeepSeek process 配置 |
| [ ] | D03 | EvoX | DeepSeek | Meta-Harness | 从 Meta 模板派生，验证 extension ABI / objective |
| [ ] | D04 | EvoX | DeepSeek | SFT | 从 DeepSeek SFT 模板派生，替换 benchmark |
| [ ] | D05 | EvoX | DeepSeek | GRPO | 参考 `docs/validation/evox-deepseek-a800-20260930/grpo-config.yaml`，迁移本机路径/GPU |

当前模板位于 `tests/fixtures/legacy_examples/comparison_recipes/`；以下清单保留历史配置与验证范围。当前没有完整 22 份开箱即用配置；表中“派生”项必须先生成并检查自己的 YAML。仅改 CLI 的 benchmark 名不能转换 benchmark 参数结构。
EvoX × Pi 的补充配置/修复另见尚未合并的 Hebe PR #21 和 Diana PR #100；不要直接混用未记录的分支或修改 submodule pin。

## 3. 机器准备与版本冻结

### 3.1 检出代码

从 Hebe 的 `feat/unified-baseline` 检出包含 process 补丁的代码，再初始化其固定 submodule；Diana 对应提交已发布到 `release`。不要用 `submodule update --remote` 替换固定版本。具体检出与安装命令见 `docs/guides/native-harness.md`。

```bash
cd AlphaHebe
git branch --show-current
git rev-parse HEAD
git submodule status --recursive
git status --short
```

此处的 SFT/GRPO 训练使用 Hebe 固定的 verl。记录实际 commit；不要使用 `git submodule update --remote` 或改用依赖仓库最新 main。
如团队改用更晚 commit，明确宣布新的统一基准，重新记录 pins；不要把旧结果自动算作新 HEAD 的结果。

### 3.2 准备隔离环境

- Python >=3.10；Hebe 环境、训练环境可以分开，但两者必须安装相同 Hebe 代码和 pinned Diana。
- 普通评测安装 Diana agents、Hebe Diana 依赖及所需 benchmark / GEPA extra，依照仓库安装文档；例如：

```bash
python -m pip install --config-settings editable_mode=compat -e './alphadiana[agents]'
python -m pip install '.[diana,ale-bench,evox-problems,gepa]'
```

- 训练环境按 `docs/guides/model_learning.md` 和 `docs/guides/baselines.md` 的 isolated trainer profile 安装 Hebe 固定的 verl、Torch/vLLM/Transformers 等。不要把这个 pip 命令当作完整 GPU 环境安装器，也不要盲目升级现有共享环境。
- 35B 四卡参考运行使用 Torch 2.10.0、Transformers 5.12.1、vLLM 0.19.1、FP32 Torch reference GDN。当前官方 verl 的依赖声明要求 Transformers <5.11，与这个历史实跑组合存在版本范围冲突；必须保留 resolver/pip check 的报告，不能宣称依赖检查全绿。用独立环境核对 actual trainer/FlashAttention 导入和真实训练，不改第三方声明来隐藏冲突。其他组合未自动获得兼容性保证。
- `training.python` 和 `training.harness_config.inference_python` 填本机环境的绝对 Python 路径；非交互 SSH 不要依赖 Conda 自动激活。
- 检查安装/import origins 和 exact pin identity。构造 preflight 失败时先解决身份/依赖问题，不要关闭 provenance 检查。

安装后，在评测和训练环境中分别执行：

```bash
python -c 'from alphahebe.integrations.diana.runtime.provenance import verify_runtime; print(verify_runtime())'
```

### 3.3 原生 harness、模型、评测器

- Pi / DeepSeek 显式使用 `runtime: process`，无需构建或启动 harness 镜像。宿主环境需安装固定版本的 Pi CLI、DeepSeek SDK 及其原生运行依赖；不要改用浮动 latest。已验证的 Pi 0.85.1 npm 包名为 `@earendil-works/pi-coding-agent`。
- 提前验证两个 harness 都能实际启动、访问指定模型服务、执行工具；不能用“模型 API HTTP 200”替代这个验证。记录 CLI/SDK/运行依赖版本，并固定这些环境；process 模式目前未自动覆盖完整宿主依赖的内容校验。
- 设置当前用户拥有、权限为 `0700` 的 `process_root`。每次执行会创建独立工作目录和 HOME；宿主进程仍具有当前用户权限，只运行受信任任务和代码，不将其视作容器级权限隔离。
- ALE 使用原始 official evaluator，仍需准备 `ale-bench` 依赖和可工作的 Docker judging 能力。取消 harness 容器不会取消评分器的容器依赖；本机 Docker 不可用时，相关 ALE 项标记 BLOCKED，不能改成 fixture 或替代 scorer 后勾选 PASS。
- EvoX 使用 clean SkyDiscover checkout，固定 revision `700711ec4c37d0be677456f66d38461310c0bcf8` 和原始 golden verifier，填写本机 `repository_path`。题目依赖/容器需逐项检查。
- HLE 固定 dataset revision/index，准备语义 judge；judge 失败算评测失败，不当成答错。该测试只能做 final audit。
- 准备真实本地 Qwen3.6-35B-A3B checkpoint；记录文件 digests。小模型/人工 fixture 可以先验 plumbing，但不能勾选此 35B benchmark 清单。
- 不把 token 写进 YAML、命令参数或报告；仅用已配置的 credential environment names。

### 3.4 GPU 与磁盘预检

```bash
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
df -h /path/to/your/run-storage
```

- 只使用已预留的空闲 GPU；串行跑 arms，避免服务和 trainer 重叠抢卡。没有空闲资源就报阻塞，不终止别人进程。
- 记录 GPU 型号、显存、数量和 device IDs。配置 `training.gpu` 与 serving TP 一致；4 卡 profile 不能只改成两卡就声称适配完成。
- 35B BF16 checkpoint 约66 GiB，FP32 导出约131 GiB。一次运行可能同时保留训练、baseline export、candidate export及临时文件；磁盘预算需按实际副本/轮数计算并留余量，不能用“有一个 checkpoint 的空间”判断足够。
- 短、可写的 TMPDIR 可避免 Ray Unix socket 路径超限。训练/评测中不改配置、源码或环境。
- 跑完后先保存并验证证据和可恢复模型，再清理本任务确认冗余的 checkpoint；不删除 live checkpoint、共享模型或其他人的数据。

## 4. 配置怎么迁移到本机

把模板复制到独立的本机配置目录，保留最终 YAML；每个 arm 使用独立 `run_id` 和全新 output。

必须逐项替换/确认：

1. Harness：`name`、`runtime: process`、原生可执行路径、`process_root`、工具 parser、context/token/call/time budgets；删除 `harness.image` / `harness.image_env` 和传入 Diana 的 `config.image`。
2. Model：非训练 arms 填 endpoint 和 credential env reference；训练 arms 填 `checkpoint_path`。
3. Training：Python、GPU、harness adapter（Pi=`hebe_pi`，DeepSeek=`hebe_deepseek`）、`training.harness_config` 中的 process 配置、TP、steps、group、micro batch、学习率、LoRA/全参数选择；删除其中的 `image`，保留 `inference_python`。
   本轮 SFT / GRPO 均显式设置 `training.total_steps: 2`；GEPA 设置 `algorithm.optimizer.steps: 2`，Meta-Harness 设置 `algorithm.optimizer.iterations: 2`，不沿用模板中的其他步数。
4. 所有 GRPO：`training.max_rollout_logprob_error: 1.0`。不要放入 `harness_config`。
5. 使用 budget finalization 时：`training.harness_config.finalize_at_budget: true`；baseline/candidate 必须使用相同 evaluation policy 并保存身份记录。它不是接受 partial answer。
6. Benchmark：真实 problem inventory / dataset indices、原始 evaluator revision、train/heldout 划分和 scorer 参数。
7. GEPA / Meta-Harness：独立 proposer 的模型、endpoint、预算和优化 objective；目标模型服务不一定托管 proposer 模型。
8. Meta-Harness：独立 clean Git baseline workspace、allowlisted source entrypoint 和正确 harness ABI。不要直接使用 active checkout 作为候选执行目录。

process 配置只增加以下执行项，其余实验设置沿用原配置：

| 项 | 普通 none / GEPA / Meta-Harness | SFT / GRPO |
|---|---|---|
| 所在位置 | `harness.config` | `training.harness_config` |
| `runtime` | `process` | `process` |
| Pi 可执行项 | `pi_bin`：本机 Pi CLI 绝对路径 | `pi_bin`：本机 Pi CLI 绝对路径 |
| DeepSeek 可执行项 | `dsh_python`：已安装 SDK 的 Python 绝对路径 | `dsh_python`：已安装 SDK 的 Python 绝对路径 |
| 工作目录 | `process_root`：本机已有个人工作目录，权限 `0700` | 同左 |

`pi_bin` 与 `dsh_python` 按 harness 二选一，不能同时设置。`debug` 不是支持的 runtime 值。不要为取消容器而改变模型、benchmark、精度 profile 或算法；仍从原配置中明确冻结这些设置。

**Split 注意事项：** ALE search 使用 public seeds，promotion 使用 private seeds；SFT/GRPO train 和 heldout problems 必须 disjoint。EvoX 不能仅凭 `mode: train/test` 宣称独立 held-out：部分原始 verifier 忽略 mode。明确记录是否使用不同题目，例如历史运行 train=`circle_packing`、heldout=`circle_packing_rect`；同题不同 mode 只能作为 confirmatory evaluation，不是严格 held-out。改变题目/划分需在配置和报告中显式声明。

## 5. 统一运行入口

先查看入口和运行配置测试（CPU，不启动模型）：

```bash
python scripts/run_baseline.py --help
python -m pytest -q tests/unit/experiments/test_baseline_config.py
```

每个 arm 都通过同一个入口运行；下面参数是占位符，替换后执行：

```bash
/absolute/hebe-env/bin/python scripts/run_baseline.py \
  --harness pi \
  --model Qwen/Qwen3.6-35B-A3B \
  --algorithm grpo \
  --benchmark ale_bench \
  --config /absolute/local-configs/A05.yaml \
  --output /absolute/run-storage/A05-fresh-run
```

取值：harness=`pi|deepseek_harness`；algorithm=`none|gepa|meta_harness|sft|grpo`；benchmark=`ale_bench|evox_problems|hle_verified`。
四个 CLI identity 参数必须与计划一致；其他实验参数由 YAML 控制。不要从源码手动调用 trainer 来替代入口验收。

推荐顺序：本机基础自测 → 两种 harness 的 none → GEPA → Meta-Harness → SFT → GRPO → HLE final audit。
GEPA/Meta-Harness 支持受身份约束的 `--resume`；SFT/GRPO/none 不支持自动 resume。失败后的重跑用新 output 并保留原失败记录。

## 6. 每类 arm 的通过标准

| 类别 | 必须有的真实证据 |
|---|---|
| none | 两次独立评估都派发冻结任务；harness 正常完成；原始 scorer 有有效结果；无缺失/伪造评分 |
| GEPA | 两轮优化尝试有完整记录；至少生成并实际评测一个新 prompt；search 和 final evaluation 完成；durable decision / selected artifact 可查 |
| Meta-Harness | 两轮提案与校验有完整记录；合法 `proposal.json`、source mutation 与语法/allowlist 校验；真实 candidate 执行评测；final decision 完成 |
| SFT | 原生完整采样与 selection；完成两个真实 optimizer steps、逐步 finite loss/grad；可验证参数变化；checkpoint 导出/独立重载；baseline/candidate 原始评分与决定 |
| GRPO | 完成两轮新的完整同版本 native groups、token/logprob/provenance；逐轮误差≤配置1.0；两轮执行真实训练，至少一次有非零梯度的真实更新与参数变化；导出重载；baseline/candidate 原始评分与决定 |

本轮 GRPO 必须验证第二轮采样确实使用第一轮新权重。不通过复用旧 batch 来“完成两轮”。组内没有奖励差异、无有效 advantage / update 的运行只能报告采样完成，不能作为有效 GRPO 更新证据。
最终 export 必须明确区分 `exported-model`（选中版本）和 `exported-candidate`（未选中的训练候选）。只验证保留的 baseline 能加载，不能证明候选导出正确。

## 7. 每个测试交什么

每项一行状态：`PASS / FAIL / BLOCKED / N/A`，同时提交以下经过脱敏的记录：

```text
Test ID / owner / machine:
Hebe SHA / Diana SHA / verl SHA / evaluator revision:
GPU type / IDs / count / available disk:
Harness runtime=process / Pi or DeepSeek native versions / executable path:
Exact command + resolved YAML + spec digest:
Requested steps=2 / actual completed steps or iterations / none evaluation run IDs:
Frozen task IDs / dataset revision / split:
Native samples / turns / token counts / finish status:
Training steps / loss / grad norm / actual changed weights (SFT/GRPO):
GRPO actual max error / limit=1.0 / strict-0.05 flag:
Checkpoint / export / independent reload validation:
Original scorer baseline/candidate scores + valid-scored counts:
Decision / selected version / candidate version:
Duration / evidence location / failed attempts:
Status / first failing stage / linked fix PR or resource request:
```

保留 `experiment.json`、`summary.json`、`history/`、训练 receipts/metrics、native captures 和 verifier 日志。Protected item-level 数据、private tokens、ground truth 和 credentials 不上传公共评论；保存在权限受控目录。公开摘要引用执行 ID / digest，不直接粘贴敏感轨迹。
跨机器可复现需要保存或可靠引用模型文件；manifest/hash 本身不是模型备份。

## 8. 跑不通怎么办

- 软件错误：提交最小复现、第一处异常、相关执行 ID；主动在所属仓库修复并发 PR，然后在新 output 重测。不要降低 evaluator、删样本或伪造 completed 状态。
- 资源不足：评论报告 GPU/内存/磁盘/容器权限和需要的资源；标记 BLOCKED。增加卡数时更新测试条件，不能把四卡结果记为两卡 PASS。
- 不同环境导致数值/行为差异：保留精度、内核、CLI/SDK/运行依赖版本和实际误差；不要仅凭别人机器通过认定自己也通过。
- 全量测试、lint、fresh install 未执行时写明原因。process 检查通过不代表容器验收通过；评分器仍需容器时，缺少容器能力依然算 BLOCKED。
- 外层异常后的遗留进程清理已有回归测试；执行结束也检查候选源码摘要。仍需在目标机器核对实际进程回收和 CLI/SDK 版本，不把本机 CPU 测试当作所有机器的实跑接受。宿主可执行路径不是完整依赖内容指纹，交付需另行记录固定安装版本。

## 9. 参考

- PR #15：https://example.invalid/private-reference
- 原22项分工：https://example.invalid/private-reference
- 最新35B实跑证据：`docs/validation/evox-deepseek-a800-20260930/`
- 运行/配置：`docs/guides/baselines.md`
- Benchmark规则：`docs/guides/benchmarks.md`
- 原生 harness / 镜像：`docs/guides/native-harness.md` 和 pinned Diana 文档；原文包含 process 与 Podman 两条路线；不要混用执行设置
- 容器环境兼容性：https://example.invalid/private-reference
- 训练环境/生命周期：`docs/guides/model_learning.md`

本文件不自动修改原 checklist 的通过状态，也不批准 PR merge。

## 10. 当前验证范围（2026-10-12）

CPU 回归：Diana 212 passed / 3 skipped；Hebe 1077 passed / 38 skipped，另 4 个 mock receipt 案例通过。构建出的 wheel 已核对 bridge 与五个原有容器构建资源；未完成真实 Podman 镜像构建验证。

Qwen3.6-35B-A3B 的无容器自定义算术 smoke 中，两种 harness 的 none、GEPA、Meta-Harness、SFT 共八项完整完成。Pi GRPO 已完成真实采样、概率检查、一步训练、checkpoint 和两份独立评估（均 2/2），便携导出与最终汇总仍在收尾；DeepSeek GRPO 尚待执行。Pi GRPO 奖励全部相同，advantage 和梯度为零，只验证功能流程，不声称质量提升。

上述实跑是修复前代码的 1-step 训练；不替代本指南要求的 2-step / 官方 benchmark 接受，也不代表本次 review 修复版已完成真实 Meta 验证。修复版两项 Meta 将另行验证并记录。
