# TeachAgent Math V3

高中数学练习与多轮讲题。学生可以先独立作答，卡住时逐步查看提示，再根据同一考点的作答记录选择下一题。练习服务在本机运行，无需模型密钥。讲题服务沿用 V2 的检索和生成配置。

[版本变更与验收](docs/v3/更新汇总.md) · [运行与复现](docs/v3/README.md) · [研究依据](docs/v3/教育理论与技术依据.md) · [下一轮目标](docs/v3/下一轮迭代.md)

## 快速开始

推荐 Python 3.12。源码包不分发原始题库、模型、虚拟环境和学生记录。已有 V2 数据的用户可按[数据准备说明](docs/v3/README.md)在独立目录放置输入。保留原始文件，图谱重建只写入 data/kg。

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-practice.txt
.\.venv\Scripts\python.exe -B -X utf8 scripts/kg_build_db.py
.\.venv\Scripts\python.exe -B -X utf8 scripts/start_v3.py
~~~

| 入口 | 适用场景 |
|---|---|
| [常规练习](启动数学练习%20V3.cmd) · 8033 | 13,068 道可检索题，908 道自动判分题，覆盖 38 个主考点 |
| [分步练习](启动数学练习%20V3%20教育实验.cmd) · 8034 | 268 道练习，其中 14 道带中间步骤自检。单独保存记录 |
| [多轮讲题接口](src/api/main.py) | 讲题服务另行启动。支持手动引导和按状态选级，调用方负责回传状态与作答观察 |

## 本版验证了什么

- [课程图谱](data/kg/README.md)涵盖 880 个知识点，106 条先修边通过无环检查。题目映射和难度仍含规则估计。
- [公开作答五折验证](data/eval/v3_learning/public_cv.json)覆盖 3,636 名学生的 159,158 次后续作答。拟合 BKT 的平均 AUC 为 0.6684。固定筛查名额时，历史错答与技能均值的组合命中更多。
- [历史回复回放](data/eval/v3/guard.json)中，原标签判为泄题的 27 条均被拦截，另外 223 条中误拦 14 条。该集合用于开发，不能据此推断新题上的漏检率。
- [论文复算](docs/v3/论文复算.md)区分复算一致和未匹配的统计量。尚无本系统的真人教学干预证据。

V2 的问答、训练与评估沿用[原技术说明](docs/v2.0/README.md)、[复现指南](docs/v2.0/复现.md)和[LoRA 评测](docs/v2.0/lora_final.md)。高考题源与归属见 [LightYourJourney/gaokao-math-latex](https://github.com/LightYourJourney/gaokao-math-latex)（CC BY 4.0），知识清单来自 math-atlas。
