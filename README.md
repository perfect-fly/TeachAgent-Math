# TeachAgent-Math v3 高中数学自适应练习与多轮讲题

基于检索增强生成（RAG）的中文高中数学引导式教学辅助系统。V3 在 V2 讲题与检索的基础上，增加基于知识图谱的本地自适应练习、BKT 掌握度追踪与 Bloom 分层挑战；讲题接口支持多轮状态跟踪、手动 L1–L3 与自适应引导，并加入不泄题输出检查、四维中文教学评分与历史错例复测。

## v3 更新

- **知识图谱与题库**。13,068 道高考真题（908 道自动判分，38 个主考点），880 个知识点、1,097 条边（先修 106 条），题目—知识点映射覆盖 11,406 题。
- **自适应练习**。6 个目标考点 + 2 个基础考点，268 道可练习题（留出 15 题）；14 道题带专项自检、答错反馈与反思。BKT 掌握度追踪只在独立作答后更新；Bloom 分层挑战与分级提示在练习页提供。
- **多轮讲题与状态**。讲题接口可选传入多轮状态：已完成步骤、当前卡点、涉及知识点、引导级别与近期对话；支持手动 L1–L3 与自适应引导（由调用端显式启用）。输出检查覆盖显式答案、跨轮列完集合、学生保留量、代写学生发言与跨行结果公式。
- **评分与回归**。四维中文评分细则：数学正确性（35）、教学推进（25）、未提前泄题（25）、引用（15）；多轮不泄题回归、历史错例复测与公开学生数据五折验证均记录在 `data/eval/` 与 `docs/v3/`。

| 实测项目 | 结果 |
| --- | --- |
| 题库与知识图谱 | 13,068 题；880 知识点；1,097 条边（先修 106）；映射 11,406 题。 |
| 公开作答五折（BKT） | 技能均值 / 默认 BKT / 拟合 BKT 平均 AUC：**0.60804 / 0.62462 / 0.66842**。固定筛查名额时“上次答错+技能均值”命中 11,632 次，拟合 BKT 11,170 次。 |
| 不泄题回放（250 条） | 已知泄题检出 **27/27**；误拦 **14/223**；精确率 **65.85%**。 |
| 多轮自适应 vs 固定 L2 | 未见整解且完成 **93.6% 对 97.6%**；每轮推进 **72.57% 对 74.10%**（首轮对照，自适应未超过固定 L2）。 |
| 自动测试 | **139 项**通过；重建题库/图谱/映射 10 个文件 SHA256 一致。 |

模拟学习研究（五组策略、模拟学生）不进入交付，仅留在本地研究副本。[提交范围与验收](docs/v3/更新汇总.md) · [使用与复现](docs/v3/README.md) · [下一轮迭代](docs/v3/下一轮迭代.md)

## 目录

```
TeachAgent-Math
├─ app\
│  ├─ index.html             V2 讲题页
│  └─ practice\              V3 自适应练习页（MathJax）
├─ src\
│  ├─ api\
│  │  ├─ main.py             FastAPI 接口
│  │  └─ practice.py         练习服务接口
│  ├─ rag\
│  │  ├─ retriever.py        BGE-M3 + ChromaDB 检索
│  │  ├─ hybrid.py           BM25/RRF、重排与相关度补位
│  │  ├─ generator.py        检索 → 上下文 → sympy → 生成
│  │  ├─ prompts.py          讲解 / 引导提示词
│  │  ├─ teaching.py         分步讲题
│  │  ├─ teaching_state.py   多轮状态
│  │  └─ answer_boundary.py  不泄题输出检查
│  ├─ learning\              知识图谱、BKT、选题与档案
│  └─ education\             分步练习（提示卡与自检）
├─ scripts\                  数据管线、评测、回归与画图
├─ docs\                     V2 技术总结、V3 说明与理论依据
├─ data\                     题库、图谱、评测记录（原始数据与索引在本地重建）
├─ models\                   BGE 模型与 reranker 权重（不进入 Git）
├─ config.py                 配置
├─ run.py                    启动入口
├─ requirements.txt          依赖
├─ requirements-practice.txt 练习依赖
└─ requirements-review.txt   复核依赖
```

## 环境与启动

推荐 Python 3.12；源码包不分发原始题库、模型、虚拟环境和学生记录。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-practice.txt
.\.venv\Scripts\python.exe -B -X utf8 scripts\kg_build_db.py
.\.venv\Scripts\python.exe -B -X utf8 scripts\start_v3.py
```

| 入口 | 说明 |
|---|---|
| 常规练习（`启动数学练习 V3.cmd`）· 8033 | 13,068 道可检索题、908 道自动判分、38 个主考点 |
| 分步练习（`启动数学练习 V3 教育实验.cmd`）· 8034 | 268 道练习，其中 14 道带中间步骤自检；独立保存档案 |
| 多轮讲题服务（`python run.py`，8000） | 需配置 `.env`（DeepSeek key）与 BGE-M3/reranker 模型；支持手动与自适应引导 |

首次访问练习页会建立本地档案；查看提示、解析或跳过后不增加独立作答证据。学生记录位于 `data/learning/`，不进入 Git。

讲题接口的后续请求需回传上一轮响应中的 `state`；`guidance: "manual"` + `level` 使用手动 L1–L3，`guidance: "adaptive"` 由状态机选级。`observation` 可携带 `outcome`、`step`、`stuck_point`、`allow_solution`、`reset`，只有明确作答观察才推进已完成步骤。详细字段见 [V3 使用与复现](docs/v3/README.md)。

## 数据准备

原始数据放在 `data\raw\`，不进入 Git。题库与图谱重建流程：

```powershell
$env:PYTHONPATH = (Get-Location).Path
python .\scripts\prepare_data.py
python .\scripts\build_knowledge.py
python .\scripts\build_index.py
python .\scripts\kg_build_db.py
```

数据来源：高考真题来自 LightYourJourney/gaokao-math-latex（CC BY 4.0），知识点来自 math-atlas 知识梳理。

- 高考真题：13,068 道（含 2,213 条多段答案、5,276 个小问）。
- 知识图谱：880 个知识点（初中 421、高中 459）、32 个板块、11 册、6 个衔接主题；1,097 条边。
- 自动判分：908 道（38 个主考点）；1 道因范围争议暂停判分。

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 服务状态与文档数 |
| POST | `/api/search` | 检索（返回片段与来源） |
| POST | `/api/chat` | 讲解模式 |
| POST | `/api/chat/guided` | 引导模式（手动 L1–L3 或自适应；支持 `state` 与 `observation`） |
| POST | `/api/chat/stream` | 流式生成（SSE） |

## 技术组成

- 前端：HTML + JavaScript + MathJax
- 服务：FastAPI + Pydantic
- 检索：BGE-M3 + ChromaDB + BM25 + RRF + bge-reranker
- 生成：DeepSeek API（兼容的本地开源生成端）
- 计算校验：sympy
- 学习追踪：BKT（`src/learning/bkt.py`）、Bloom 分层、知识图谱先修关系
- 配置：python-dotenv

## 参考与引用

- Bastani 等，PNAS 2025：练习表现与独立考试的区分。
- Pardos 与 Bhandari，PLOS ONE 2024：分层提示与中间步骤。
- Krathwohl，2002：Bloom 修订分类。
- Corbett 与 Anderson，1994；Badrinath 等，2021（pyBKT）：知识追踪（BKT）。
- Liang 等，2026（K12-KGraph）：课程对齐知识图谱与先修关系。
- Wood 等，1976；Shute，2008：支架式提示与形成性反馈。
- Panadero 与 Jonsson，2013：评分量表。

## 当前局限

- 双人评分与自动评分待采集；真实学习结果与课堂效果未验证。
- 多轮自适应讲题首轮未超过固定 L2；输出检查在 250 条历史回放中有 14 条误拦。
- 教师知识点核验未做（106 条先修、1,662 题待定、1 题暂停判分）。
- 旧错例为旧模型结果，本次未重新推理；公开数据上部分原论文统计未精确复现。

## 数据与模型

- 高考真题：LightYourJourney/gaokao-math-latex，CC BY 4.0。
- 知识点：math-atlas 知识梳理。
- 模型：BAAI/bge-m3、BAAI/bge-reranker-base、DeepSeek API。
- 代码许可证：MIT。
