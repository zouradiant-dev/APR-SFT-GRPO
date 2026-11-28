# APR-SFT-GRPO

用单卡 LoRA SFT 和执行反馈 GRPO，让语言模型在同一份回答里生成 Python 反例断言和修复补丁。评测分别检查补丁是否通过原测试、断言能否揭错，以及两者是否同时成立。

**项目论文** · [Segment-Specific Rewards and Assertion Grounding in Program Repair（英文 PDF）](paper/APR-GRPO-English.pdf) · [LaTeX 源码与编译说明](paper/README.md)

## 最新实验 · Qwen3.5-2B

P0 分别给补丁和断言分配奖励与组内优势。推理阶段的 SCEG 用补丁执行结果校正断言，再验证它是否能揭露缺陷，额外模型生成次数为 0。

| dev100 + MBPP 88，合计 188 题 | SFT | G192 seed 42 | G192 seed 43 | G349 续训 seed 42 |
|---|---:|---:|---:|---:|
| 补丁通过原测试 | 118 | **126** | 124 | 123 |
| 严格联合，单次生成 | 44 | 51 | 49 | **53** |
| 严格联合，开启 SCEG | 99 | **107** | 105 | 104 |

两次 G192 相比 SFT 分别多修对 8 题和 6 题，单次生成的严格联合分别多 7 题和 5 题。当前采用 **G192 seed 42 + SCEG**。G349 从同一权重多训练 157 道原题，单次生成的严格联合有所提升，开启 SCEG 后比 G192 少 3 题。

- [项目结构、奖励设计与完整运行命令](experiments/qwen35-p0/README.md)
- [逐题指标和 CPU 复算](experiments/qwen35-p0/results/README.md)
- [历史 Qwen2.5 实验](#历史实验)

## 历史实验

以下记录使用 Qwen2.5-Coder-1.5B-Instruct，独立于上述 Qwen3.5 实验。

seed46/47/48分别从各自的三断言SFT30检查点出发，纯GRPO各训练50步。下表为三seed平均的**原联合成功率**：

| 路线 | 开发100 | 已查看52 |
|---|---:|---:|
| SFT30起点 | 38.00% | 40.38% |
| 纯GRPO，4候选/题 | 41.00% | 42.31% |
| 纯GRPO，8候选/题 | **41.00%** | **42.31%** |
| GRPO8＋断言监督保留 | 42.00% | 41.67% |
| 额外断言监督50步 | 42.67% | 40.38% |

**纯GRPO8相对原SFT30平均提高3.00和1.92个百分点。** 两套集合均已用于开发，主指标的配对任务bootstrap区间跨0；这是开发观察。最终混合路线相对额外监督的优势方向不一致，尚未确认GRPO普遍优于继续SFT。[实验细节与逐seed计数](docs/EXPERIMENTS.md)保留完整对照和不确定性。

评估对每个模型、每道题只生成一次greedy回答。训练中的4/8候选不是评估时的best-of-4/8。SFT30指在已保存的较长SFT起点上额外进行30步三断言监督，不能理解为从原始基座累计只训练30步。

## 实现内容

- **单actor与固定参考**：原基座冻结；同seed SFT30作为固定KL参考，actor始终为单rank16 LoRA，参考适配器不与actor叠加。
- **执行反馈**：区分修复原测试通过、参考断言正确、有效揭错和修复一致性；基础设施错误会停止训练。
- **奖励约束**：所有断言参考PASS且至少有一个有效反例，才给正奖励；增加有上限的不同输入覆盖加分，重复断言不增加覆盖。
- **训练诊断**：保存候选及执行轨迹，检查奖励组方差、有效学习信号、全屏蔽token、有限损失/梯度和固定参考是否更新。
- **监督消融**：相同三断言SFT30起点，比较纯GRPO、GRPO＋0.05断言监督保留、只监督；直接监督只作用于断言、格式和EOS。

```mermaid
flowchart LR
  S[SFT30 / each seed] --> G[Pure GRPO50 / 4 or 8 candidates]
  S --> H[GRPO8 + assertion replay50]
  S --> C[Assertion replay only50]
  S --> E[One greedy answer per evaluation task]
  G --> E
  H --> E
  C --> E
```

## 历史实验的本地复算

Python3.10及以上，仅需标准库：

```bash
git clone https://github.com/zouradiant-dev/APR-SFT-GRPO.git
cd APR-SFT-GRPO
python summarize.py --check
python verify_release.py
python -m unittest discover -s tests -v
python train.py --config configs/grpo8.json --dry-run
```

`summarize.py`从2,280条公开逐题标签重算两套集合、五条路线、三个seed的成绩，不执行模型和任务程序。`--check`将计数与历史汇总核对；这些标签是原运行记录的派生数据，复算不等于独立重放原始评分。

## 历史训练与评估代码

[运行说明](docs/RUNNING.md)提供依赖、任务格式、原生LoRA训练与单回答评估入口。历史GPU环境为RTX4090、PyTorch2.7.0+cu126、TRL0.18.2、PEFT0.15.2；依赖版本见[requirements.train.txt](requirements.train.txt)。

本公开版抽取已完成实验的训练组件，新增可移植路径参数。奖励、固定参考和监督掩码保留原实现；云端启动、完整断点封条及历史机器绑定已移除。公开入口通过静态、配置及CPU单元检查，发布时没有重新执行GPU端到端训练。

## 历史代码目录

```text
aprkit/                 任务解析、执行器、评分、单actor/固定参考和数值监控
*_reward.py             测试正确性、有效反例和输入覆盖奖励
masked_data.py          断言/格式/EOS监督掩码
anchor_loss.py          混合训练及只监督控制的相同示范顺序
train.py / evaluate.py  可移植训练入口 / 原生LoRA单回答评估
configs/                SFT30、GRPO4/8、混合和只监督配置
data/                   原任务ID与哈希、外部任务格式说明
results/                逐题指标、汇总及训练侧计数
summarize.py             无GPU成绩复算
tests/                  奖励、配置、数据边界和结果一致性检查
docs/                   设计、实验和运行说明
provenance/              公开文件哈希、来源与提取说明
```

公开包约定只发布源代码、配置和必要的派生结果；模型权重、完整基准程序、原始响应、完整训练日志、云端传输脚本和个人路径均不在包内。训练和模型评估需要自行准备相应基座、适配器起点及任务数据；完整权重不随本仓库分发。

## 来源

任务研究基于[APR-RL](https://github.com/Tomsawyerhu/APR-RL)，模型分别使用 [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) 和 [Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct)，任务来源为HumanEval与MBPP。保留[Apache-2.0许可证](LICENSE)、[上游许可证](UPSTREAM_LICENSE)及[来源说明](NOTICE)。
