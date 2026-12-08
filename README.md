# TeachAgent-Math v2.0 高中数学引导式教学系统

基于检索增强生成（RAG）的中文高中数学问答与引导式教学系统。用高考真题与 math-atlas 知识点构建知识库，支持 BGE-M3 稠密检索、BM25 + RRF 混合检索和 bge-reranker 重排；问答支持 DeepSeek 和兼容的本地开源生成端，支持讲解与苏格拉底式引导（L1/L2/L3）两种模式，计算类题目用 sympy 自动校验。

## v2.0 更新

- **检索与知识库**。将混合检索、重排和按相关度补位接入讲题流程，保留 v1 检索选项。补充方差更新和贝叶斯反推来源两条知识，包含适用条件、推导和例题。跨文档题按年份、卷别和题号分别定位指定原题。
- **讲题与引导**。在相应推导步骤标注证据 ID。L1 用一个问题启发，L2 给当前卡点的一步提示，L3 给完整讲解。缺图或缺条件时追问，部分资料齐全时先解答有依据的子问。用回归题检查裂项、条件概率、引用与页面公式。
- **两阶段 LoRA**。用 Qwen2.5-7B-Instruct 完成格式对齐与多轮教学能力对齐，对原模型、旧两阶段和新两阶段的 390 条回复进行匿名评分。新版应用可切换生成端，重训适配器供实验对照。

| 实测项目 | 对照结果 |
| --- | --- |
| 独立检索（30 道改写题、30 道未入库新题） | 原混合重排到加入分差补位，Hit@8 从 **40/60 提升到 42/60**。 |
| 多轮引导（9 题、25 轮） | v1 到 v2.0，低级别提示有效推进从 **8/12 提升到 12/12**，提前泄露完整答案均为 **1/12**。 |
| 跨文档与步骤引用 | 6 道跨文档题，两份证据均找到从 **2/6 到 6/6**，两份证据均用对从 **2/6 到 5/6**。6 道独立的引用题，步骤级 F1 从 **45.7% 到 80.0%**。 |
| 长资料与信息不足 | DeepSeek 三个真实资料包输入为 **44,679–49,769 tokens**，开源 Qwen3 两次收尾复测为 **40,939** 和 **41,076 tokens**。缺资料时具体追问且未擅给唯一值从 **5/8 到 7/8**。 |
| 两阶段 LoRA（五组对照） | Qwen 原版到新格式适配器，格式综合通过从 **2/28 到 13/28**。新格式到新能力适配器，多轮推进从 **12/50 到 15/50**，L3 遵循从 **7/8 降到 1/8**。新能力适配器相较旧版，独立题推进从 **4/18 到 6/18**，数学正确从 **14/18 降到 10/18**。 |

各行使用各自固定题单。普通改写仍有漏召回，完整学生建模与自适应引导级别尚待完成。 [完整技术总结](docs/v2.0/README.md) · [复现步骤](docs/v2.0/复现.md) · [LoRA 五组评测](docs/v2.0/lora_final.md)

## 目录

```
TeachAgent-Math
├─ app\
│  └─ index.html             单页网页前端（MathJax 公式、引用侧栏）
├─ src\
│  ├─ api\
│  │  └─ main.py             FastAPI 接口
│  └─ rag\
│     ├─ retriever.py        BGE-M3 + ChromaDB 和 v1 检索入口
│     ├─ hybrid.py           BM25/RRF、BGE 重排与相关度补位
│     ├─ generator.py        检索 → 上下文 → sympy → DeepSeek 生成
│     ├─ prompts.py          讲解 / 引导（L1-L3）提示词
│     └─ sympy_tool.py       sympy 计算校验（失败不阻塞）
├─ scripts\                  数据管线、评测、SFT 数据生成、画图
├─ cloud_training\           两阶段 LoRA 配置及训练、开发数据
├─ cloud_eval_lora_final\    五组 LoRA 对照的题单与评分脚本
├─ data\                     知识条目与评测记录，原始数据和索引在本地重建
├─ models\                   BGE 模型与 reranker 权重（不进入 Git）
├─ config.py                 配置
├─ run.py                    启动入口
└─ requirements.txt          依赖
```

## 环境与启动

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

# 复制 .env.example 为 .env，填写 DEEPSEEK_API_KEY
# BGE-M3 放到 models\bge-m3，reranker 放到 models\bge-reranker-base

python run.py
```

浏览器打开 `http://127.0.0.1:8000`。

课程电脑已有本地模型、虚拟环境和补充题库索引时，在项目目录的 PowerShell 中运行 `.\scripts\start_local.ps1`。等到服务启动完成后从上述网址打开讲题页，使用期间保留启动窗口。若地址栏显示 `file://`，说明浏览器打开的是静态 HTML 文件，请改用服务地址。

讲题页的「检索」可切换 **v1 原检索** 和 **混合检索加重排**。混合选项首次使用时从当前 Chroma 文档建立 BM25，并加载本地 `models/bge-reranker-base/`。默认讲题取重排后的前 8 条。两个选项都用同一套证据 ID 提示，右栏显示回答实际标注并能对应到当轮资料的来源。

混合检索每路先取前 20 条做 RRF，将融合前 10 交给重排器，再从每路取前 50 的融合结果提出最多两条新候选。新候选的重排分高出当前第 8 名超过 1.0 时才换入。历史实验结果见 [独立检索评测](data/eval/independent_retrieval/README.md) 和 [补位对照](data/eval/retrieval_fusion_gate/README.md)。

本机已有评测索引时，可用 [讲题对照报告中的启动命令](data/eval/teaching_retrieval/README.md#本机启动与复现) 打开讲题页并切换两组。

「教学策略」可独立选择分步引导或 v1 原讲题。分步策略在 1 级只问一个问题，在 2 级只推进当前卡点，选 3 级或讲解模式可给完整解答。缺图或缺必要条件时先问清楚，再根据原题和学生补充的信息继续。引用标在所用的推导步骤旁，引导的前两级只在侧栏显示来源，避免参考例题摘录直接带出解答。想继续追问时保留当前对话，学生已完成的步骤会一并传入。

云端（AutoDL）：

```bash
unzip -n cloud_deploy/project_bundle.zip 'data/processed/documents.jsonl'
cp .env.example .env
bash scripts/start_cloud.sh
```

## 数据准备

原始数据放在 `data\raw\`，不进入 Git。处理流程：

```powershell
$env:PYTHONPATH = (Get-Location).Path
python .\scripts\prepare_data.py
python .\scripts\build_knowledge.py
python .\scripts\build_index.py
```

数据来源：高考真题来自 LightYourJourney/gaokao-math-latex（CC BY 4.0），知识点来自 math-atlas 知识梳理。

v2.0 验收及本地演示所用的补充索引共有 **12,552 条**，包含两条新增知识。早期数据统计记录如下：

- 高考真题：12,535 道（1952–2026，全部带解析/答案）。
- 知识点：49 条（初中 13 板块 + 高中 19 板块 + 11 册 + 6 衔接）。
- 文档总数：12,584 条；向量维度 1024（BGE-M3）；ChromaDB 索引约 137 MB。

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 服务状态与文档数 |
| POST | `/api/search` | 检索（返回片段与来源） |
| POST | `/api/chat` | 讲解模式 |
| POST | `/api/chat/guided` | 引导模式（level 1/2/3） |
| POST | `/api/chat/stream` | 流式生成（SSE） |

请求可用 `retrieval: "v1"` 或 `retrieval: "hybrid"` 显式切换。讲题接口显式选择后会返回 `retrieved_evidence_ids`、`unresolved_evidence_ids` 和带 ID 的实际引用，SSE 在结束事件返回。省略 `retrieval` 时使用原 v1 检索。

`teaching: "stepwise"` 开启新版步骤与引导，并返回 `steps`、`next_question` 以及证据 ID 字段。`teaching: "v1"` 或省略该字段时使用原讲题提示。检索选择和教学策略可以独立切换。

## 技术组成

- 前端：HTML + JavaScript + MathJax
- 服务：FastAPI + Pydantic
- 检索：BGE-M3 + ChromaDB + BM25 + RRF + bge-reranker
- 生成：DeepSeek API
- 计算校验：sympy
- 配置：python-dotenv

## v1.0 历史评测

**检索组件消融（300 题）**

| 配置 | Recall@1 | Recall@5 | MRR |
|---|---|---|---|
| Dense (BGE-M3) | 92.7% | 99.3% | 0.956 |
| Hybrid (BM25+RRF) | 95.3% | 99.3% | 0.974 |
| Hybrid + Rerank | 96.7% | 100% | 0.983 |

> 说明：检索评测为自检索（query 为题目原文），Recall 被系统性高估，不作为能力结论。

**引用与延迟（20 题）**

| 指标 | 数值 |
|---|---|
| 引用 Precision / Recall / F1 | 0.93 / 0.17 / 0.29 |
| 无引用回答率 | 10% |
| 检索延迟 / 生成延迟 | 0.5 s / 4.8 s（网络正常时） |

图表见 `data/eval/figures/`。

## 当前局限

- 历史检索表使用自检索。新增独立检索评测覆盖 60 道改写题与新题，仍需扩大真实学生问法的覆盖。
- 历史生成准确率基于 100 道选择题的选项。新增 [8 道开放题对照](data/eval/teaching_retrieval/README.md) 已逐题检查推导和引用，样本仍小。
- 已用真实真题多文档包实测超过 32k tokens，拒答和幻觉结果限于专项题单。
- 已完成 Qwen2.5-7B-Instruct 两阶段 LoRA 及五组对照。完整讲解和不泄题仍有回退，适配器作为实验成果保留。

## 数据与模型

- 高考真题：LightYourJourney/gaokao-math-latex，CC BY 4.0。
- 知识点：math-atlas 知识梳理。
- 模型：BAAI/bge-m3、BAAI/bge-reranker-base、DeepSeek API。
- 代码许可证：MIT。

