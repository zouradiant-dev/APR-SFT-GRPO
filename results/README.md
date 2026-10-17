# 公开结果

- `per_task_metrics.csv`：五条路线×三个seed×(100+52)题，共2,280条标签。只含任务身份、二值评估结果和断言数，不含任务源码或原始回答。
- `summary.json`：原运行核验后的逐seed统计、辅助指标与历史配对描述区间。
- `rollout_diagnostics.json`：训练侧奖励分组、候选计数等诊断；训练候选不能当作独立评估成绩。

`joint_success`是原联合成功，`strict_success`额外要求全部生成断言参考正确。`repair_pass`为原测试修复通过，`format_valid`为回答格式有效，`all_reference_pass`要求至少一条且所有参考断言PASS，`has_valid_counterexample`表示存在参考PASS/缺陷语义失败的测试。

路线名称：`sft30`、`grpo4`、`grpo8`、`hybrid`、`supervision_only`。`reserved52`是历史集合键，对外称“已查看52”，不代表它仍是未查看保留测试。

运行`python summarize.py --check`核对原/严格成功计数。公开标签派生自已核验的原始执行记录，计算和校验标签不等于从完整程序重新执行评分。完整原始记录和模型资产未随此源代码包分发。
