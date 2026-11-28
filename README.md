# APR-SFT-GRPO · 让模型同时修复代码和生成测试

模型读入一道 Python 题和一个有缺陷的函数，在同一次回答中先写能揭露缺陷的断言，再给出修复后的函数。项目考察两个问题：训练时用执行结果给补丁和断言分别打分，能否让模型第一次就写对两者？推理时运行已经生成的补丁，又能校正多少断言？

[英文论文（PDF）](paper/APR-GRPO-English.pdf) · [逐题结果与字段说明](experiments/qwen35-p0/results/README.md) · [训练与 GPU 评测](experiments/qwen35-p0/README.md) · [论文源码与编译](paper/README.md)

## 实验结果

主实验在相同的 188 道题上比较 Qwen3.5-2B 的初始监督微调模型（SFT）和强化学习模型（GRPO）。每个模型每题只生成一次。下表均为成功题数，分母为 188。

| 模型 | 补丁通过原测试 | 初答严格联合成功 | 执行校正后严格联合成功 |
| --- | ---: | ---: | ---: |
| LoRA SFT | 118 | 44 | 99 |
| **G192 · seed 42** | **126** | 51 | **107** |
| G192 · seed 43 | 124 | 49 | 105 |
| G349 · 从 G192 seed 42 续训 | 123 | **53** | 104 |

**严格联合成功**要求补丁通过原测试，所有生成断言都通过参考实现，其中至少一条能让缺陷实现失败，且补丁通过全部这样的反例。

- **GRPO 的收益**可以从初答看到。G192 seed 42 比 SFT 多修好 8 题，多 7 题同时满足严格联合要求。两个模型都做执行校正后，差距为 8 题（99 → 107）。
- **为什么选 G192？** G349 多训练了 157 道题，初答严格联合多 2 题（51 → 53），执行校正后少 3 题（107 → 104）。项目最终采用执行校正后的回答，因此选用 G192 seed 42。其 107 题中，56 题来自 100 题开发集，51 题来自 88 题 MBPP 留出集。
- 两个评测集均参与过项目迭代。G192 的两次训练共用有序题单，seed 43 还包含实现修订。这里的训练对照是原始 SFT 检查点，同预算继续 SFT 仍待验证。[分数据集结果与训练设置](experiments/qwen35-p0/README.md)

## 在 CPU 上复算结果

在仓库根目录使用 Python 3.10 或更高版本运行以下命令。它们只用标准库和公开的逐题标签，无需下载模型或数据集。

```bash
python -B experiments/qwen35-p0/results/summarize.py --check
python -B summarize.py --check
python -B verify_release.py
```

第一条复算上表的 Qwen3.5 实验。看到 `Verified: 1,028 labels in 11 run/split groups.` 即表示公开汇总与逐题标签一致。第二条复算早期 Qwen2.5 的 2,280 条记录，第三条核对发布文件指纹。同一题可出现在多个运行中。[逐题 CSV](experiments/qwen35-p0/results/per_task_metrics.csv) · [分评测集汇总](experiments/qwen35-p0/results/summary.json)

## 模型如何训练和评分

1. **监督微调。** 用 349 道 HumanEval / MBPP 原题对应的 1,473 条缺陷记录训练一个 LoRA 适配器，让模型学会先输出断言、再输出完整补丁。[数据格式与来源](experiments/qwen35-p0/README.md#数据格式和来源)
2. **分段 GRPO。** G192 在 192 道训练题上各采样 4 份回答。断言按输入能否区分缺陷、期望值是否正确等信号评分，补丁按原测试和有效反例的通过情况评分。两组奖励分别在同题候选间比较，同一个 LoRA 适配器据此学习哪些断言和补丁更值得生成。[奖励实现](experiments/qwen35-p0/span_credit.py)
3. **执行校正。** 本项目把在生成后执行补丁、校正和筛选断言的流程称为 *self-consistent execution grounding*（SCEG）。它复用初答中的补丁和缺陷函数，无需额外调用模型。补丁也可能给出错误期望值，因此离线评测另用参考实现核验。[SCEG 实现](experiments/qwen35-p0/ttsv.py) · [方法来源](paper/README.md#evidence-and-attribution)

复跑 GPU 训练需要另行准备任务 JSONL、基座和相应起始适配器。仓库提供配置、数据指纹和派生指标。执行模型生成的 Python 代码时使用隔离环境。[GPU 运行说明](experiments/qwen35-p0/README.md#gpu-运行)

## 早期实验与项目来源

在 Qwen2.5-Coder-1.5B-Instruct 上，三个训练种子分别从各自的 SFT30 检查点出发。在相同的 100 道开发题上，每题采样 8 个训练候选的 GRPO 将平均原联合成功率从 **38.00% 提至 41.00%**，严格联合从 **14.67% 提至 20.67%**。原联合要求至少生成一条有效反例，且补丁通过原测试和全部有效反例。按题配对的 bootstrap 给出原联合增幅的 95% 描述区间为 −1 至 +7 个百分点。[逐种子结果与对照](docs/EXPERIMENTS.md) · [历史训练入口](docs/RUNNING.md) · [历史奖励设计](docs/REWARD.md)

先写测试再给补丁的任务设置沿用 [Repair-R1](https://arxiv.org/abs/2507.22853)，数据来自作者发布的 [APR-RL](https://github.com/Tomsawyerhu/APR-RL)。两个实验阶段分别使用 [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) 和 [Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct)。

[Apache-2.0 许可](LICENSE) · [上游许可](UPSTREAM_LICENSE) · [来源与归属](NOTICE)
