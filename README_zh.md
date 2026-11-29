<p align="center">
  <img src="docs/assets/alphahebe-logo.png" alt="AlphaHebe logo" width="240">
</p>

<h1 align="center">AlphaHebe</h1>

<p align="center">
  <strong>基于任务反馈的智能体 Harness 与模型优化。</strong>
</p>

<p align="center">
  <a href="README.md">English</a> | 中文
</p>

<p align="center">
  <a href="#核心特性概览">核心特性</a> ·
  <a href="#实验结果">实验结果</a> ·
  <a href="#安装指南">安装指南</a> ·
  <a href="#运行示例">运行示例</a> ·
  <a href="docs/README.md">文档</a>
</p>

AlphaHebe 在限定预算内诊断任务反馈、提出 Harness 修改或模型更新方案、评估候选方案并选择下一版本。运行历史会完整保留产出物版本、评分与演进谱系。

## 核心特性概览

| 类别 | 能力 |
| --- | --- |
| 优化目标 | 提示词（Prompts）、技能（Skills）、工作流（Workflows）、源代码与模型检查点（Checkpoints） |
| Harness 优化方法 | GEPA/ComBEE、TextGrad、SkillOpt、Meta-Harness 与 AFlow |
| 模型优化方法 | SFT、DPO、GRPO、CoDaPO、RewardFlow 与 OPD（[训练配置说明](docs/guides/model_learning.md)） |
| 分布式训练 | 基于 verl 的多节点 SFT 与 GRPO（[环境配置](docs/guides/verl-installation.md#multi-node-sft-and-grpo)） |
| 搜索控制 | 预算约束下的候选提议、候选评估与选择 |
| 运行历史 | 版本化产出物、评分与谱系追踪；支持指定路径的断点恢复 |
| 示例任务 | ALE-Bench 与三个 SkyDiscover 数学优化任务 |

## 生命周期

模型/智能体运行时负责执行 **Run**；Hebe 负责步骤 **1–4**。

![模型/智能体 Run 产生轨迹与反馈。Hebe 执行诊断、提议、评估与选择；选出的版本在预算范围内返回 Run，且全程保留运行历史。](docs/assets/improvement-lifecycle.svg)

[架构设计](docs/architecture/ownership.md) · [方法参考](docs/reference/methods.md) · [运行历史与恢复](docs/guides/history-and-recovery.md)

## 实验结果

报告分数包含第 0 轮已验证的初始解；均值 ± 样本标准差均基于全部三次运行计算。

### 使用 AlphaHebe 优化 Pi 智能体

![仅 Pi 运行的最终历史最优结果：基于随机种子 0、1 与 2 的均值和样本标准差（含已验证初始解）。固定 Pi 基线为灰色，Hebe 方法为绿色系；纵轴断点表示截断坐标轴。](docs/assets/pi-only-final-best-bars.png)

### 使用 AlphaHebe 优化 AlphaApollo

![AlphaApollo 负责运行智能体，AlphaDiana 负责评测性能，AlphaHebe 负责优化 Harness 或模型。三者共享 AlphaCore。](docs/assets/agent-ecosystem.svg)

![Apollo 记录的最优结果：截至 2026 年 11 月 28 日 00:40 HKT 快照的三个随机种子均值与样本标准差（含未完成运行）。固定基线为灰色，Hebe 方法为绿色系；纵轴断点表示截断坐标轴。](docs/assets/apollo-best-bars.png)

## 安装指南

安装采用 Conda 配合对应的源码检出或源码分发包（sdist）。第一方依赖均固定到精确的发布提交（commit）。需要 Python **3.10+**，下文以 **3.12** 为例。以下命令要求相关固定提交已在公开仓库中可用；当前候选版本尚未发布至公开仓库。

```bash
conda create -n alphahebe python=3.12 pip -y
conda activate alphahebe
python -m pip install ".[cli,diana,gepa]"
python -m pip check
```

[安装配置说明](docs/guides/installation.md)列出了固定的依赖提交及候选 wheel 安装路径。访问 Apollo 轨迹需安装可选依赖 `apollo`。有关固定版本的 Pi 运行时、任务资产与本地评测器（native judge）前置条件，请参阅[基准测试配置](docs/guides/benchmarks.md#task-assets-and-scoring)。

## 运行示例

以下命令针对已有模型服务端点运行 GEPA。部署环境变量只需配置一次；其中 `SKYDISCOVER_ROOT` 用于三个数学优化任务。

```bash
export MODEL="served-model-name"
export OPENAI_BASE_URL="http://127.0.0.1:8000/v1"
export OPENAI_API_KEY="endpoint-api-key"
export PI_BIN="/path/to/pinned/pi"
export SKYDISCOVER_ROOT="/path/to/pinned/skydiscover"
```

### ALE-Bench

```bash
ALE_TASK=ahc027 bash examples/ale_bench/run_gepa.sh
```

### Circle Packing

```bash
bash examples/skydiscover_math_optimization/circle_packing/run_gepa.sh
```

### Autocorrelation C₃

```bash
bash examples/skydiscover_math_optimization/third_autocorr_ineq/run_gepa.sh
```

### Finite Sets C₆

```bash
bash examples/skydiscover_math_optimization/sums_diffs_finite_sets/run_gepa.sh
```

优化配方（recipes）已内嵌于各脚本中。使用 `--help` 可查看全部选项；`validate` 用于编译校验配置，不会实际调用模型或评测器。每个任务同时提供 `run_naive.sh` 用于运行固定 Pi Harness 基线。更多内容请参见[其他方法、参数与断点续跑](docs/guides/quickstart.md)。

[API 参考](docs/reference/public-api.md) · [开发指南](docs/development/README.md) · [验证范围](docs/reference/validation.md) · [发布说明](docs/release-notes.md)

## 引用

如果您在研究中使用了 AlphaHebe，请引用 [AlphaApollo](https://arxiv.org/abs/2510.06261)：

```bibtex
@article{zhou2025alphaapollo,
  title   = {{AlphaApollo}: A System for Deep Agentic Reasoning},
  author  = {Zhou, Zhanke and Cao, Chentao and Feng, Xiao and Li, Xuan and Li, Zongze and Lu, Xiangyu and Yao, Jiangchao and Huang, Weikai and Cheng, Tian and Zhang, Jianghangfan and Jiang, Tangyu and Xu, Linrui and Zheng, Yiming and Miranda, Brando and Liu, Tongliang and Koyejo, Sanmi and Sugiyama, Masashi and Han, Bo},
  journal = {arXiv preprint arXiv:2510.06261},
  year    = {2025}
}
```

[Apache 2.0](LICENSE) · [第三方许可声明](third_party/NOTICE.txt)
