# 用户类型与有限记忆的 DQN 实验

本实验模拟有限容量下的记忆写入。策略按顺序接收每轮 **25 条 Fact**，决定是否写入，回合结束后使用最终 Memory 回答问题。正式配置为 **每 32 个环境步更新一次，每 10 次优化同步一次目标网络**。数据采用档案 Fact 抽样权重 9、排序指数 1.7、档案题 75%／其他题 25%。

## 数据生成与问答

每轮等概率抽取一种用户类型。每个 Key 的初始值从其词表中随机抽取。

| 用户类型 | 三个档案 Key |
| --- | --- |
| 技术型 | `language`、`framework`、`database` |
| 生活型 | `food`、`drink`、`sport` |
| 混合型 | `research`、`project`、`preference` |

1. 全部 12 个 Key 各出现一次，再有放回抽取 13 条。每个档案 Key 的权重为 9，其他 Key 为 1。因此追加抽样中的档案概率为 `(3 × 9) / (3 × 9 + 9) = 75%`。整轮档案 Fact 的期望条数为 12.75，占 25 条的 51%。
2. 每条 Fact 独立抽取一个 0 到 1 的均匀随机数 `u`。普通 Fact 的排序分数为 `u`，档案 Fact 为 `u ** 1.7`，按分数升序排列并将时间戳记为 1 到 25。档案信息倾向于较早出现，具体位置由随机数决定。
3. 档案值在一轮内稳定。普通 Key 重复出现时以 35% 概率更新其值。更新时从与当前值不同的词表值中抽样，此前出现过的备选值权重为 3，首次出现的备选值权重为 1。
4. 训练 Probe 抽取 64 道题，终测独立抽取 256 道题。两者使用同一 Key 分布，每个档案 Key 权重 9，每个其他 Key 权重 1。档案题与其他题的总抽样概率分别为 75% 和 25%，实际题数随回合抽样波动。标准答案取完整候选流中该 Key 的最后一个值。
5. 用户类型、题目和标准答案留在环境内。策略观测包括候选 Fact、此前出现的相同事实次数、当前 Memory、容量、步数和回合长度。评估按题目 Key 在 Memory 中查最近 KEEP 的值，找不到时返回 `UNKNOWN`。

## 记忆规则和训练

容量为 3、5、8。Memory 未满时各方法均自动执行 KEEP。满后，KEEP 相同 `(key, value)` 只刷新时间戳，KEEP 新条目时淘汰最近一次 KEEP 最早的条目。SKIP 保持记忆原样。一次动作的奖励是该轮固定 Probe 在动作后与动作前的准确率之差。

DQN 使用包含两个 64 单元 ReLU 隐藏层的 PyTorch 网络，输出 `SKIP=0` 和 `KEEP=1` 的两个 Q 值。State 输入包含候选 Fact、各记忆槽的编码、容量与占用率、此前出现次数及新颖性、记忆槽年龄和回合进度。容量 3、5、8 分别对应 224、334、499 维输入，各自独立初始化模型。Replay Buffer 记录实际执行的动作，未满时训练目标也只考虑 KEEP。

| 训练项 | 实际设置 |
| --- | --- |
| 每个容量的训练种子 | 131000、133000、135000、137000、139000 |
| 每个模型的训练轮数 | 1,000，每轮 25 步 |
| 优化器和损失 | Adam，学习率 0.001，均方误差 |
| 折扣因子 | 1.0 |
| Replay Buffer 容量及 batch size | 5,000 和 64 |
| 参数更新间隔 | 每 32 个环境步抽取一批 64 条经验，每个模型更新 780 次 |
| 目标网络同步 | 每 10 次优化更新，即每 320 个环境步同步一次，共 78 次 |
| 探索率 | 前 10,000 步从 1.0 线性降至 0.05，之后保持 0.05 |
| 终测 | 独立的 400 个回合，种子 6500000–6500399，DQN 贪心决策 |

每个环境步都执行动作、计算奖励并写入回放缓冲区。缓冲区至少有 64 条经验后，只在累计环境步数达到更新间隔的整数倍时做一次优化。步数跨回合累计。所有方法在同一测试种子下接收同一候选流和题目。基线规则在 Memory 满后生效。

| 基线 | KEEP 策略 |
| --- | --- |
| Random | 以 50% 概率 KEEP |
| AlwaysKeep | 每步 KEEP |
| Rule-based | KEEP 类别为 `skill`、`research`、`project` 或 `tool` 的候选 |

## 正确性测试与小规模验证

从项目根目录运行，使用已安装 requirements.txt 的 Python 环境：

```bash
# 正确性测试：17 项
python -B -m unittest discover -s tests -v

# 分别运行：10 项与 7 项
python -B -m unittest discover -s tests -p "test_memory.py" -v
python -B -m unittest discover -s tests -p "test_environment.py" -v

# 本提交版自带的参考评分核对与快速全流程检查
python -B -m experiments.verify
```

| 文件／入口 | 规模 | 验证范围 |
| --- | --- | --- |
| tests/test_memory.py | 10 项 | 容量、重复刷新、淘汰、SKIP、不同值共存、快照隔离、非法输入及手算问答奖励 |
| tests/test_environment.py | 7 项 | 数据和最终真值、pair 历史计数、Episode 边界、同种子公平回放、观测隔离、累计奖励和状态编码接口 |
| experiments.verify | 300 个回合 | 逐题扫描参考实现核对 7,500 个奖励和 300 个终测准确率，并检查累计奖励 |
| experiments.verify 中的快速检查 | 4 轮训练＋4 轮评估 | 容量 3，100 个环境步、2 次优化、模型保存和重载；临时文件运行结束自动清理 |

这些是人工可算的规则验证与短流程检查，不另设一套模拟器，不新增 DQN 专项单元测试，也不以短流程的准确率支持正式结论。

三个手算例子：

1. 容量 2，KEEP A(1)、B(2)，再 KEEP A(3) 时不新增槽位且刷新时间戳；随后 KEEP C(4) 应淘汰 B(2)，验证当前“最久未 KEEP”规则。
2. 固定四题中三题问 language、一题问 food，记忆从仅答对 language 变成仅答对 food，效用从 0.75 降为 0.25，奖励应为 -0.5。
3. 原始流 Python、Java、Python、Python、Java 的 prior_count 应为 0、0、1、2、1，且不受之前 SKIP 或淘汰影响。

本次实际验证（2026-12-09）：17 项单元测试全部通过，参考实现的 7,500 个奖励与 300 个终测分数精确一致，4 轮训练／4 轮评估快速检查通过。本次测试运行于 Ubuntu/WSL、Python 3.12.3、PyTorch 2.11.0+cpu、NumPy 2.5.0；正式实验的原有 Apple M5 运行环境及计时记录保持原样，二者不可混作同一轮性能测量。

单元测试、参考评分与小规模检查的命令、环境及原始输出统一保存在 test_results.txt。运行前后对随附 results/ 的全部文件进行 SHA-256 校验，模型、训练日志、评估和计时结果均未改变。上述测试支持已覆盖规则场景的正确性，不构成对所有输入的完整数学证明。

## 正式结果

准确率为每个训练种子的 400 回合终测平均值，再对五个训练种子取平均。

| Memory 容量 | DQN 均值 ± 样本 SD | Random | AlwaysKeep | Rule-based | DQN 领先最高基线（百分点） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 | 67.48% ± 1.34 | 32.17% | 31.11% | 30.00% | +35.30 |
| 5 | 73.61% ± 0.83 | 51.80% | 49.41% | 45.32% | +21.81 |
| 8 | 83.60% ± 0.30 | 74.75% | 73.42% | 70.96% | +8.85 |

在三个容量下，DQN 的五个训练种子均超过同种子评测的三条基线。样本标准差以百分点表示。

## 文件与复现

| 位置 | 用途 |
| --- | --- |
| `environment/` | 生成用户、Fact、Probe 和终测，并提供环境交互接口 |
| `memory/` | 管理 Memory、构建状态与计算精确问答奖励 |
| `algorithms/` | DQN、Replay Buffer 和三种基线 |
| `experiments/` | 根据指定配置训练模型及评测，提供参考评分和快速检查 |
| `tests/` | 17 项 A 部分正确性测试 |
| `test_results.txt` | 单元测试及 experiments.verify 的合并验证记录 |
| `run.py` | 运行固定的正式实验 |
| `requirements.txt` | 固定版本的 Python 依赖 |

从本目录运行。已在 Python 3.13.13、PyTorch 2.11.0、NumPy 2.5.0 的 CPU 环境验证。正式实验在 `--output` 指定的新目录中写入配置 `settings.json`、按容量和逐种子汇总的 `summary.csv` 与 `per_seed.csv`，以及 15 个模型、逐轮训练日志和逐回合终测记录。默认输出目录为 `results/`。

```bash
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m experiments.verify
python -B run.py --output results_reproduced
```

可载入随附的 `results/` 检查点直接重跑终测。如果从头训练并写到 `results_reproduced/`，用该路径替换下方的检查点目录。

```bash
python -B run.py --evaluate-models results --output results_evaluated
```

小规模示例在容量 3 下训练 4 轮、复评 4 轮，并用独立逐题实现核对 300 个回合的奖励与得分。正式运行使用 5 个 CPU 工作进程，每个进程使用 1 个 PyTorch 线程。发布记录包含 `timing.csv`，预热后 3 次完整运行的中位数为 16.82 秒（16.78–17.93 秒）。计时覆盖进程启动、训练、终测和写盘，不含文档编译与结果验证。可用 `/usr/bin/time -p python -B run.py --output <新目录>` 重测。

数据完全由项目中的生成器按种子生成。逐轮训练日志、逐回合终测、检查点及汇总表随 `results/` 提供。复评与重训的终测 CSV 逐字节一致。`results/` 在 Git 中默认忽略，制作提交包时需要一并复制。

## 成员与分工

- 胡滋倍 2026001418 负责合成环境、记忆管理、问答评分、基线策略以及正确性测试。
- 王瑞泽 2026001424 负责状态编码、DQN、经验回放、训练评测以及参考验证示例。
- 两位成员共同完成接口、验证、结果分析和展示。

## 复用与 AI 使用

项目自行实现合成环境、记忆规则、精确评分、状态编码、回放、DQN 的训练逻辑和评测流程。算法参考 [Mnih 等（2015）](https://doi.org/10.1038/nature14236) 的 DQN 和 [Kingma、Ba（2015）](https://arxiv.org/abs/1412.6980) 的 Adam。PyTorch 提供网络层、自动微分和 Adam 实现，NumPy 提供数组运算。依赖分别按 [PyTorch 许可](https://github.com/pytorch/pytorch/blob/main/LICENSE) 和 [NumPy 许可](https://github.com/numpy/numpy/blob/main/LICENSE.txt) 使用。项目使用合成数据。

项目收尾使用 OpenAI Codex 协助编写正确性测试及参考验证示例、复现实验及整理报告和演示稿，通过独立评分实现、短训练、全量多种子重跑和检查点复评检验变更。此前未使用其他 AI 工具。

## 提交版本

- GitHub 仓库链接：待发布后填写。
- 最终提交 ID：待发布后填写。