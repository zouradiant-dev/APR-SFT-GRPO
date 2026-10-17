# 运行和复现范围

## 无GPU核对

```bash
python summarize.py --check
python -m unittest discover -s tests -v
python train.py --config configs/grpo8.json --dry-run
```

前两项验证公开派生计数、奖励边界和配置/数据契约；不会下载模型、采样答案或执行基准程序。`--dry-run`只检查配置，不把缺失的数据和权重标记为已验证。

## GPU环境和外部资产

历史环境为Linux、Python3.10、单张RTX4090 24GB，torch2.7.0+cu126、transformers4.51.3、TRL0.18.2、PEFT0.15.2、accelerate1.6.0、datasets3.6.0、NumPy1.26.4。

先按机器CUDA环境安装对应PyTorch，再安装`pip install -r requirements.train.txt`。固定参考接线和数值监控依赖这里的TRL/PEFT接口，不能直接套到其他版本。

需自行准备：

1. 原始Qwen2.5-Coder-1.5B-Instruct完整本地基座与tokenizer。
2. 对应rank16起点adapter：GRPO、混合及只监督需要同seed SFT30；SFT30阶段本身从已保存的长SFT adapter开始。
3. [任务JSONL](../data/README.md)，训练48题及每题三条校对断言；评估任务与训练按原任务ID隔离。

本仓库公开原任务ID、派生指标及哈希，不分发完整benchmark程序、原始模型响应、基座和adapter。因此公开结果可以直接复算；从公开文件独立重建原训练轨迹还需要外部任务与对应起点资产。

## 可移植训练入口

以下命令是入口示例，路径由使用者提供；本次发布没有执行这些GPU命令。

```bash
export CUDA_VISIBLE_DEVICES=0
python train.py --config configs/grpo8.json --seed 46 \
  --base-model /path/to/original-base \
  --initial-adapter /path/to/seed46-sft30 \
  --train-file /path/to/train48.jsonl \
  --output-dir outputs/seed46-grpo8
```

同一起点分别选`configs/grpo4.json`、`configs/hybrid.json`或`configs/supervision_only.json`可查看相应训练路线。SFT30选择`configs/sft30.json`并提供之前的长SFT起点。每个seed单独训练，不能用一个checkpoint只改rollout seed代替。

`train.py`拒绝非空输出目录、丢题或截断的数据预算、非单rank16 actor以及非有限权重。它调用抽取的历史核心实现，重新组织了路径/数据入口；没有包含原云端编排器的完整断点封条、自动恢复或上传下载协议，也没有为新入口重跑GPU端到端验证。精确恢复原优化器轨迹需要完整checkpoint；最终adapter不能代替optimizer/RNG状态。

## 原生LoRA评估

```bash
python evaluate.py \
  --base-model /path/to/original-base \
  --adapter /path/to/final-adapter \
  --tasks /path/to/evaluation.jsonl \
  --output outputs/evaluation.jsonl
```

评估固定单回答greedy、seed42、提示预算1536、生成预算1024和15秒执行预算，直接在原基座加载一个actor adapter。结果写入新的JSONL，已有输出不会覆盖。评估seed42是固定生成设置，不是三个训练seed的替代。

执行器采用AST过滤、受限环境变量及可用时的进程资源限制，它不是完整的操作系统安全沙箱。实际执行生成程序应使用隔离实验环境；发布时的本地检查只处理静态字符串和保存标签。
