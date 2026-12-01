# MathRAG 高中数学引导式教学系统

基于检索增强生成（RAG）的中文高中数学问答与引导式教学系统。用高考真题与 math-atlas 知识点构建知识库，支持 BGE-M3 稠密检索、BM25 + RRF 混合检索和 bge-reranker 重排；问答通过 DeepSeek 生成，支持讲解与苏格拉底式引导（L1/L2/L3）两种模式，计算类题目用 sympy 自动校验。

## 目录

```
TeachAgent-Math
├─ app\
│  └─ index.html             单页网页前端（MathJax 公式、引用侧栏）
├─ src\
│  ├─ api\
│  │  └─ main.py             FastAPI 接口
│  └─ rag\
│     ├─ retriever.py        BGE-M3 + ChromaDB + BM25/RRF + 知识点优先
│     ├─ generator.py        检索 → 上下文 → sympy → DeepSeek 生成
│     ├─ prompts.py          讲解 / 引导（L1-L3）提示词
│     └─ sympy_tool.py       sympy 计算校验（失败不阻塞）
├─ scripts\                  数据管线、评测、SFT 数据生成、画图
├─ train\llamafactory\       两阶段 LoRA SFT 配置
├─ data\                     原始数据与可重建产物（不进入 Git）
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

cd D:\桌面\DSH\TeachAgent\TeachAgent-Math
python run.py
```

浏览器打开 `http://127.0.0.1:8000`。

云端（AutoDL）：

```bash
unzip cloud_deploy/project_bundle.zip
cp .env.example .env
bash scripts/start_cloud.sh
```

## 数据准备

原始数据放在 `data\raw\`，不进入 Git。处理流程：

```powershell
$env:PYTHONPATH = "D:\桌面\DSH\TeachAgent\TeachAgent-Math"
python .\scripts\prepare_data.py
python .\scripts\build_knowledge.py
python .\scripts\build_index.py
```

数据来源：高考真题来自 LightYourJourney/gaokao-math-latex（CC BY 4.0），知识点来自 math-atlas 知识梳理。

数据规模：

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

## 技术组成

- 前端：HTML + JavaScript + MathJax
- 服务：FastAPI + Pydantic
- 检索：BGE-M3 + ChromaDB + BM25 + RRF + bge-reranker
- 生成：DeepSeek API
- 计算校验：sympy
- 配置：python-dotenv

## 评测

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

- 检索评测为自检索，不能代表跨语料或改写问法的真实召回。
- 生成准确率基于选择题选项判定（100 题），样本较小，judge 可能偏松。
- 长上下文（>32k）未做专项验证；拒答与幻觉率未单独评测。
- 微调训练未执行（SFT 数据与训练配置已完成）。

## 数据与模型

- 高考真题：LightYourJourney/gaokao-math-latex，CC BY 4.0。
- 知识点：math-atlas 知识梳理。
- 模型：BAAI/bge-m3、BAAI/bge-reranker-base、DeepSeek API。
- 代码许可证：MIT。
