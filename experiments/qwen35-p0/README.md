# Qwen3.5-2B 自动程序修复

给模型题意和缺陷函数，让它先输出包含 1–3 条断言的 JSON，再输出完整 Python 补丁。训练和评测用执行结果检查断言与补丁。

- **SFT**：对 349 道 HumanEval/MBPP 原题的 1,473 条缺陷记录做 LoRA SFT。监督区间覆盖断言、补丁与回合结束 token。
- **GRPO**：从 SFT adapter 出发，每题在线采样 4 份回答。各用一套指标为断言区段和补丁区段计算组内优势。两者共享同一个基座和可训练 LoRA，SFT adapter 冻结为 KL 参考。
- **SCEG**：在单次生成之后执行候选补丁，尝试校正断言期望值，并用缺陷实现检验能否揭错。补丁保持原样，额外模型生成次数为 0。离线评分另用参考实现和原测试检查结果。

## 奖励与指标

补丁奖励由原测试通过（权重 0.85）和补丁通过有效反例的比例（0.15）组成。有效反例要求参考实现通过且缺陷实现语义失败。超时不计为揭错。

断言奖励由找到可区分输入（0.40）、至少一条有效反例（0.30）、参考断言通过率（0.20）和有反例且全部断言正确的加分（0.10）组成。参考断言失败时，可以在训练评分器中探查同一输入下参考与缺陷实现的返回。输入能区分两者、期望值写错的断言得到部分训练奖励。

默认按同题候选做奖励均值中心化，不除组内标准差。JSON 和 Python 区段各使用自己的优势，JSON 内的逐断言分数在回答内中心化后叠加到相应 token。v2 的损失按序列有效 token 数归一。 [奖励代码](span_credit.py)

**原联合**要求补丁通过原测试、至少有一条有效反例且补丁通过全部有效反例。**严格联合**额外要求全部生成断言通过参考实现。

## 评测结果

每个模型每题生成一份贪心回答。开发集是 70 道 MBPP 和 30 道 HumanEval，留出集是 88 道 MBPP。按原题切分训练和评测。MBPP 88 已用于项目迭代和对比。

| 路线 | dev100 补丁 | dev100 严格，单次 → SCEG | MBPP 88 补丁 | MBPP 88 严格，单次 → SCEG |
|---|---:|---:|---:|---:|
| SFT | 65/100 | 24 → 51 | 53/88 | 20 → 48 |
| G192 seed 42 | **69/100** | 28 → **56** | 57/88 | 23 → 51 |
| G192 seed 43 | 68/100 | 26 → 53 | 56/88 | 23 → **52** |
| G349 续训 seed 42 | 65/100 | **29** → 54 | **58/88** | **24** → 50 |

两轮 G192 共用有序题单，seed 43 同时纳入了 dropout 和无组内对比信号时的训练修订。G349 从 seed 42 的最终 adapter 热启动，学习率从 1e-5 降至 5e-6，KL 参考仍为原始 SFT adapter。实际完成了 157 道新增题。开启 SCEG 后，G192 seed 42 的严格联合总数为 107/188，G349 为 104/188。

[结果目录](results/README.md)包含 11 组纯 SCEG 评测的 1,028 条逐题标签及 CPU 复算程序。对 GRPO 的主对照使用原始 SFT 权重，继续 SFT 的同预算对照属于后续实验。

## 本地检查

从仓库根目录运行，使用 Python 3.10 或以上。

```bash
python -B experiments/qwen35-p0/results/summarize.py --check
python -B -m unittest discover -s experiments/qwen35-p0/tests -v
python -B experiments/qwen35-p0/train_sft.py --dry-run --train-file experiments/qwen35-p0/examples/toy.jsonl
python -B experiments/qwen35-p0/train_p0.py --dry-run
python -B experiments/qwen35-p0/eval_p0.py --dry-run
```

本地检查覆盖派生指标、奖励、评分器、断言改写和 CLI。单元测试和 [JSONL 样例](examples/toy.jsonl)使用合成任务。训练和评测的 dry run 检查入口与配置。

## GPU 运行

历史训练使用单卡 RTX 4090、BF16、PyTorch 2.7、Transformers 5.3 和 PEFT 0.19.1。先安装与机器 CUDA 环境匹配的 PyTorch，再安装[训练依赖](requirements.train.txt)。默认使用 `Qwen/Qwen3.5-2B` 的固定修订 `15852e8c16360a2fea060d615a32b45270f8a8fc`，也可在各入口用 `--base-model` 指定本地目录。

准备训练与评测 JSONL。SFT 入口会生成供 GRPO 使用的起始 adapter。公开仓库提供源码、配置、数据指纹与派生指标。完整基准任务、原始生成和权重按其原始来源获取。

```bash
P0=experiments/qwen35-p0
TRAIN_FILE=data/local/train1473.jsonl
DEV_FILE=data/local/dev100.jsonl
HOLDOUT_FILE=data/local/holdout88.jsonl

python -m pip install -r "$P0/requirements.train.txt"

python "$P0/train_sft.py" --train-file "$TRAIN_FILE" --output-dir outputs/qwen35-sft

python "$P0/train_p0.py" \
  --start-adapter outputs/qwen35-sft/final_adapter \
  --train-file "$TRAIN_FILE" --cases-from "$P0/configs/g192-seed43.json" \
  --output-dir outputs/qwen35-g192-seed43 --max-tasks 192 \
  --num-generations 4 --lr 1e-5 --seed 43

for split in dev100 holdout88; do
  if [ "$split" = dev100 ]; then eval_file="$DEV_FILE"; else eval_file="$HOLDOUT_FILE"; fi
  python "$P0/eval_p0.py" --adapter outputs/qwen35-g192-seed43/final_adapter \
    --eval-file "$eval_file" --output-dir "outputs/qwen35-g192-seed43-$split" \
    --max-rounds 0 --max-new-tokens 1024
done
```

评测输出按题保存同一补丁的初答和 SCEG 结果，并生成配对 `comparison.md`。换数据或权重时使用独立输出目录。加 `--no-sceg` 可只跑单次生成。训练入口采用当前实现，历史 seed 42 的训练记录与当前代码有实现差异。

从 G192 adapter 复用 G349 的训练清单时，使用 `--cases-from experiments/qwen35-p0/configs/g349-continue-seed42.json --max-tasks 349 --skip-tasks 192 --seed 42 --lr 5e-6`，并分别传入对应 G192 的 `--start-adapter` 和原始 SFT 的 `--ref-adapter`。这条命令使用新优化器完成后续阶段。

### 数据格式和来源

- 每行包含 `dataset`（`human_eval` 或 `mbpp`）、`id`、`question`、`entry_point`、`buggy_code`、`ground_truth` 和 `test_code`。SFT 数据额外包含由三条验证过的断言组成的 `supervised_tests`。
- `configs/` 保存历史有序训练题单、设置与数据 SHA-256。若外部训练集的 `case_id` 与历史不匹配，可去掉 `--cases-from`，由当前入口重新选题。
- P0 训练、评分与推理代码从 2026-11-27 的项目归档整理，复用仓库 `aprkit/` 的同版评分器。历史 Qwen2.5 结果保留在仓库根目录。项目延续 [APR-RL](https://github.com/Tomsawyerhu/APR-RL) 的任务设置与 [Apache-2.0](../../LICENSE) 许可。执行生成程序时使用隔离环境。
