# 任务格式与数据范围

`task_manifest.json`只包含训练48、开发100、已查看52的原任务ID和case哈希。三组原任务ID互不重叠。仓库不携带原题文本、正确解答、缺陷程序、测试集或原始模型回答。

外部任务JSONL每行需要：

| 字段 | 内容 |
|---|---|
| dataset | `mbpp`或`human_eval` |
| id | 原任务ID，保留来源前缀 |
| question | 函数规范 |
| entry_point | 函数入口名称 |
| ground_truth | 参考实现源码 |
| buggy_code | 待修复的缺陷源码 |
| test_code | 原测试；HumanEval格式含`check`函数 |
| gold_tests | 已知正确反例列表，用于GRPO token预算检查，不作为policy输入 |
| supervised_tests | SFT30/监督保留时提供三条已校对断言 |
| case_id | 可省略；若提供，必须等于规范化内容生成的digest |

仅有结构检查不等于监督语义已正确。原实验在进入GPU训练前检查参考断言正确、可揭错、长度预算及任务隔离；自行准备数据时需要完成同样的资格核对。

原始研究任务来源：[APR-RL](https://github.com/Tomsawyerhu/APR-RL)、[HumanEval](https://github.com/openai/human-eval)、[MBPP](https://github.com/google-research/google-research/tree/master/mbpp)。从各自上游获取数据并遵守其条款，模型另从Qwen官方模型页获取。
