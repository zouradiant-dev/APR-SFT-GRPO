# Qwen3.5 P0 公开评测结果

[逐题标签](per_task_metrics.csv)包含 1,028 条配对记录，覆盖 11 个运行和评测集组合。每条记录同时保存单次贪心生成后的评分与 SCEG 后的评分。SCEG 通过执行代码校正和筛选断言，纳入的运行均为零额外模型生成。

| 运行键 | 权重 | dev100 | holdout88 |
|---|---|---:|---:|
| sft | LoRA SFT 起点 | 100 | 88 |
| old_grpo48 | 旧 GRPO48 | — | 88 |
| p0_g48 | P0 v1，48 道训练题 | 100 | 88 |
| g192_seed42 | P0 v2，192 道训练题，seed 42 | 100 | 88 |
| g192_seed43 | P0 v2，192 道训练题，seed 43 | 100 | 88 |
| g349_seed42 | 从 G192 seed 42 续训 157 道题 | 100 | 88 |

归档缺少旧 GRPO48 在 dev100 上的纯 SCEG 逐题记录，因此该组留空。额外调用模型的 TTSV r1 属于另一次实验，未纳入。holdout88 为固定的 88 道 MBPP 留出题。

## 字段与复算

CSV 的键是 `run`、`split` 和 `case_id`，另含基准题目 ID。`initial_` 和 `final_` 前缀分别表示 SCEG 前后，以下评分字段均为 0 或 1。

| 指标 | 含义 |
|---|---|
| `format_valid` | 回答能解析为断言与补丁 |
| `repair_pass` | 补丁通过题目的原测试 |
| `has_valid_counterexample` | 至少有一条断言在参考实现通过、在缺陷实现语义失败 |
| `all_reference_pass` | 至少有一条断言，且全部通过参考实现 |
| `joint_success` | 补丁通过原测试与全部有效反例，并且有效反例非空 |
| `strict_success` | 原联合通过，且全部断言通过参考实现 |

`initial_valid_tests_passed` 表示固定补丁通过初答中的全部有效反例。初答无有效反例时该项为 1。`summary.json` 的 `conservative_final` 在 SCEG 后的原联合和严格联合上增加此条件，便于检查是否有靠移除初始有效反例而转正的题。

~~~bash
python -B experiments/qwen35-p0/results/summarize.py --check
~~~

复算脚本检查字段格式、二值标签、计数、同一评测集的题目一致性及联合指标的逻辑关系。运行时只读取公开标签，不加载权重或执行任务程序。

## 来源

标签由 2026-11-27 实验保留的 11 份纯 SCEG `ttsv_results.json` 的 `initial_score` 和 `final_score` 字段派生。原始归档 SHA-256 为 `c8d33e8c7f445532e22d59f1cfd64799371d6d036f12d5c9c4ae7c507bcb1982`。公开文件仅含题目身份及派生评分，不随附任务源码、模型回答、训练日志或权重。
