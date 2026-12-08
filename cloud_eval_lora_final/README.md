# 第一项收尾评测

在云端 `TeachAgent-Math-Cloud` 项目根目录解压本包。评测只运行本地生成和评分，不启动训练。五组使用同一个 Qwen2.5-7B-Instruct 底座、共同提示词、BF16、贪心解码及每条回复 384 个生成 token 上限。

| 组别 | 适配器路径 |
| --- | --- |
| Base | 原版 Qwen |
| 旧格式 SFT | `outputs/stage1_format` |
| 旧能力 SFT | `outputs/stage2_capability` |
| 新格式 SFT | `outputs/lora_data_revision/stage1_format` |
| 新能力 SFT | `outputs/lora_data_revision/stage2_capability` |

冻结题单有 28 道历史回归题和 13 道独立新题，对应每组 48 条和 30 条待评分回复。共 390 条。每组先按相同历史生成同一轮，第二轮统一回放题单给定的教师上一轮，衡量同等上下文下的推进与核对能力。结果应区分历史回归和独立新题。此设计不测模型自由展开整段多轮时的累积效果。

评测将汇总级别遵循、逐档遵循、来源末行、LaTeX、数学及提示正确率、多轮推进、不泄题以及直接核对后是否停下。人工评分时先读 `review.tsv`，以匿名编号逐条打分。评分完成后再由脚本读取 `review_key.json` 解盲，报告阶段间百分点和逐题改善、退步。固定用例不因结果而改写，出现缺陷时记录在结果中。

运行方式：

```bash
/opt/llm-train/bin/python cloud_eval_lora_final/run_eval.py check
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /opt/llm-train/bin/python cloud_eval_lora_final/run_eval.py generate
```

返回 `outputs/lora_final_acceptance/LoRA-Final-Review.zip` 供匿名评分。压缩包附上的训练损失只用于训练记录。早期和本次训练的开发集有差异，结论使用这轮配对评测的实测分数。
