# DQN Memory Management

用深度 Q 网络（DQN）研究有限容量下的智能体记忆写入：当用户事实逐条到达时，策略应该保留哪些信息，才能更好地回答后续问题？

项目提供一个可复现的结构化模拟环境，以及 DQN、三种基线、正确性测试和实验运行工具。数据完全由本地生成器产生，无需外部数据集、LLM API 或 API 密钥。

## 项目流程

每个 Episode 生成一位模拟用户和 25 条按时间到达的 Fact。策略根据当前候选事实和已保存的记忆选择动作，环境更新 Memory，并通过问答准确率的变化提供奖励。

```text
用户与事实生成 → 当前观测 → KEEP / SKIP → Memory 更新
                     ↑                       ↓
                     └──── 下一步观测与奖励 ────┘

Episode 结束 → 用独立抽取的终测题评价最终 Memory
```

- **KEEP**：保存新键值对，或刷新已有键值对的保留时间。
- **SKIP**：记忆不变。
- **容量约束**：Memory 未满时统一 KEEP；满后写入新条目，淘汰最近一次 KEEP 时间最早的条目。
- **问答规则**：按问题的 key 检索最近 KEEP 的值，缺失时返回 `UNKNOWN`。
- **奖励**：在同一组固定探测题上，计算 `操作后准确率 − 操作前准确率`。

策略观测不包含用户类型、未来事实、评分题目或标准答案。

## 安装

推荐使用独立的 Python 环境。项目依赖固定为：

```text
numpy==2.5.0
torch==2.11.0
```

正式结果使用 Python 3.13.13；正确性测试另在 Python 3.12.3 的 Ubuntu/WSL CPU 环境验证。实验不要求 GPU。

```bash
git clone https://github.com/hzb418/dqn-memory-management.git
cd dqn-memory-management
python -m pip install -r requirements.txt
```

以下命令均从项目根目录运行。`-B` 用于避免生成 Python 字节码缓存。

## 快速检查

运行全部 17 项 A 部分正确性测试：

```bash
python -B -m unittest discover -s tests -v
```

分别运行记忆与奖励测试、环境与观测接口测试：

```bash
python -B -m unittest discover -s tests -p "test_memory.py" -v
python -B -m unittest discover -s tests -p "test_environment.py" -v
```

运行参考评分核对和小规模全流程检查：

```bash
python -B -m experiments.verify
```

该脚本核对 7,500 个逐步奖励和 300 个终测分数，再完成容量 3 下的 4 轮训练、模型保存与加载以及 4 轮评估。临时模型自动清理。短流程用于确认项目能完整运行，不用于比较策略性能。

现有验证记录见 [test_results.txt](test_results.txt)。17 项单元测试、参考评分核对和小规模检查均已通过。

## 运行完整实验

```bash
python -B run.py --output results_reproduced
```

默认运行容量 3、5、8，各使用 5 个训练种子，共训练 15 个模型。每个模型训练 1,000 个 Episode，并在同一批 400 个独立测试 Episode 上评估 DQN 和三种基线。

默认使用 5 个工作进程，每个工作进程使用 1 个 PyTorch CPU 线程。可降低进程数：

```bash
python -B run.py --output results_single_worker --workers 1
```

输出目录必须事先不存在，以防覆盖已有模型和记录。实验生成：

| 文件 | 内容 |
| --- | --- |
| `settings.json` | 数据、训练与评估配置及种子 |
| `summary.csv` | 按容量汇总的结果 |
| `per_seed.csv` | 每个训练种子的评估均值 |
| `query_archive_75/capacity_*/seed_*/model.pt` | 模型检查点 |
| 同目录的 `training.csv` | 逐轮训练记录 |
| 同目录的 `evaluation.csv` | 各方法逐回合评估记录 |

`results/` 及指定的常用复现目录被 Git 忽略。仅克隆仓库不会自动获得这些目录中的模型；可以通过上述命令重新训练。

## 使用已有模型重新评估

完成前面的训练后，使用生成的检查点重新运行终测：

```bash
python -B run.py --evaluate-models results_reproduced --output results_evaluated
```

该命令加载模型，不执行训练；生成的评估目录同样必须是新目录。检查点目录应包含与当前固定实验配置一致的 `settings.json` 和模型文件。

## 环境与训练设置

环境使用 12 个属性键，包含技术型、生活型和混合型三种模拟用户。每类用户有三个稳定的档案键，其余属性允许随时间更新。

- 每个键先出现一次，再按权重有放回抽取 13 次，共 25 条事实。
- 档案键在补充抽样中的单键权重是普通键的 9 倍，且在排序时倾向于较早到达。
- 档案值在本轮内稳定；普通属性重复出现时，以 0.35 的概率更新为不同值。
- 每轮固定 64 道训练探测题，另独立抽取 256 道终测题。两组题中，档案题总抽样概率为 75%。
- 标准答案取原始事实流中该键最后出现的值，与策略是否保存该事实无关。

| DQN 设置 | 值 |
| --- | --- |
| 隐藏层 | 两层，每层 64 个 ReLU 单元 |
| 优化器／学习率 | Adam／0.001 |
| 损失函数 | 均方误差 |
| 折扣因子 | 1.0 |
| Replay Buffer／batch size | 5,000／64 |
| 参数更新 | 经验至少达到 64 条后，每 32 个环境步优化一次 |
| 目标网络同步 | 每 10 次优化同步一次 |
| 每个模型总环境步／优化次数 | 25,000／780 |
| 探索率 | 前 10,000 步由 1.0 线性降至 0.05，此后固定 |

容量 3、5、8 的状态维度分别为 224、334、499，包含候选事实、记忆槽内容、容量、占用率、历史频次、新颖性、槽位年龄和回合进度。

## 基线与实验结果

所有方法使用相同测试种子、容量和环境规则。Memory 满后，各基线采用以下决策：

| 方法 | 写入策略 |
| --- | --- |
| Random | 以 0.5 的概率 KEEP |
| AlwaysKeep | 始终 KEEP |
| Rule-based | 仅 KEEP `skill`、`research`、`project`、`tool` 类事实 |

下表来自本版本随附实验记录：先对每个模型的 400 个测试 Episode 求平均，再汇总 5 个训练种子。DQN 的标准差以百分点表示。

| Memory 容量 | DQN 均值 ± 样本 SD | Random | AlwaysKeep | Rule-based |
| --- | ---: | ---: | ---: | ---: |
| 3 | **67.48% ± 1.34** | 32.17% | 31.11% | 30.00% |
| 5 | **73.61% ± 0.83** | 51.80% | 49.41% | 45.32% |
| 8 | **83.60% ± 0.30** | 74.75% | 73.42% | 70.96% |

这些结果针对当前合成数据分布和固定淘汰规则。跨平台或软件版本变化可能带来数值差异；这里不保证任意环境中重新训练都逐字节一致。

## 目录结构

```text
environment/          用户、事实和问题生成器；reset/step 环境
memory/               MemoryBank、状态编码和精确问答评分
algorithms/           DQN、Replay Buffer 和基线
experiments/          训练、评估及参考验证入口
tests/                记忆、奖励与环境接口的 17 项单元测试
run.py                完整实验入口
requirements.txt      固定依赖版本
test_results.txt      已执行的测试与验证记录
```

## 局限

当前任务使用结构化键值事实和精确检索，尚未覆盖自然语言抽取、语义检索或真实长期对话。稳定属性的出现频率、到达顺序及出题概率由生成器设定，结果应结合这些假设理解。奖励依赖隐藏的模拟探测题，并非现实中的即时用户反馈。

## 参考与依赖

- Mnih et al. [Human-level control through deep reinforcement learning](https://doi.org/10.1038/nature14236), 2015.
- Kingma & Ba. [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980), 2015.
- PyTorch 提供网络层、自动微分与 Adam；NumPy 提供数组计算。依赖分别遵循 [PyTorch 许可](https://github.com/pytorch/pytorch/blob/main/LICENSE) 和 [NumPy 许可](https://github.com/numpy/numpy/blob/main/LICENSE.txt)。
