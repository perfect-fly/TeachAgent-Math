# v1.1 高中数学独立评测

42 道原创单选题覆盖函数与方程、三角、数列、解析几何、概率统计、导数、向量与立体几何及复数七组，每组 6 道。每题有固定 ID、四个选项、标准选项和参考推导。评测时模型只收到题干与选项，参考答案留在评分端。题单适合验证同题评测流程，并观察这批常规题的表现。

## 题库隔离

对照 v1.0 归档 `cloud_deploy/project_bundle.zip` 里的 12,535 道题，以及与题库一起建索引的 15 条知识点。按格式规范化的题干及换数后的题干查重，再取三字片段 Dice 相似度的较大值。0.62 及以上标为待复核。另逐题查阅得分最高的候选，并替换了复核中发现的相同递推条件和可能相近的题型。最终保留 42 题，最高候选相似度为 0.47619。查重范围为这份题库快照，向量索引的条数和原文也在正式跑分前逐条核验。题库原始材料来自 [gaokao-math-latex](https://github.com/LightYourJourney/gaokao-math-latex)，采用 CC BY 4.0。

## 两组设置

Base 使用 v1 的讲解系统提示词，只提供当前题目。RAG 使用 v1 的双路稠密检索和 `Generator.answer()`。两组共用生成后端、温度 0.3 和最终选项格式，评测中均关闭 SymPy，以便只比较检索上下文的影响。RAG 的候选片段保留在逐题结果中，便于检查错因。课程项目原有服务代码和默认工具配置不受此评测设置影响。

只接受显式单选结论。未解析出答案计为答错，服务错误单列，并从两组共同的准确率分母排除。两组结果按题目 ID 配对，只有同一题的两组响应都正常时才统计补救和拖累。中断后可用同一配置重新运行，脚本保留已经完成的题目，并重跑发生服务错误的题目。

## 重新运行

在项目根目录运行。环境依赖以 `requirements.txt` 为基础，使用原项目的 BGE-M3 权重，下载到 `models/bge-m3/`。本轮固定权重提交为 `5617a9f61b028005a4858fdac845db406aefb181`。生成端用本地已忽略的 `.env` 配置。

这台 Windows 机器上的 Chroma 1.5.9 写入中文路径后无法重新打开 HNSW。对纯 ASCII 盘符做过写入和重开验证。以下命令把仓库临时映射到空闲的 Q 盘，实际文件仍留在仓库中。如果已建好同一份索引，保留其对应目录并跳过建库命令。

```powershell
subst Q: (Get-Location).Path
if ($LASTEXITCODE -ne 0) { throw 'Cannot create the Q: mapping' }
try {
    $env:INDEPENDENT_EVAL_INDEX_DIR = 'Q:/data/processed/independent_v1_1_chroma_ascii'
    $env:EMBEDDING_DEVICE = 'cuda'
    $env:EMBED_BATCH_SIZE = '8'
    .\.venv\Scripts\python.exe -B scripts/eval_ablation.py --build-index
    if ($LASTEXITCODE -ne 0) { throw 'Evaluation index build failed' }
    .\.venv\Scripts\python.exe -B scripts/eval_ablation.py --workers 4
    if ($LASTEXITCODE -ne 0) { throw 'Evaluation did not complete' }
} finally {
    subst Q: /D
}
.\.venv\Scripts\python.exe -B scripts/analyze_ablation.py
```

CUDA 建库和检索查询均使用 BFloat16 自动混合精度。评测脚本调用原建库逻辑，并把索引写到独立的 `data/processed/independent_v1_1_chroma_ascii/`。单独验证题单可运行 `scripts/eval_ablation.py --audit-only`。

`questions.json` 是冻结题单，`overlap_audit.json` 是题库查重记录，`ablation_independent.json` 是逐题结果和运行配置。原有自检索实验文件可作为历史记录保留。

## 2026 年 12 月 4 日首次实测

运行使用 v1.0 的 `d2e1fc5` 推理代码以及评测目录里的题单。生成 API 接受 `deepseek-chat`，两组实际返回的模型名均为 `deepseek-flash`。42 个题目 ID 全部配对，共 84 条有效响应，无服务错误。

| 指标 | Base | v1 RAG |
| --- | ---: | ---: |
| 严格格式下答对 | 42/42 | 41/42 |
| 严格格式准确率 | 100% | 97.62% |
| 最终选项格式失败 | 0 | 1 |
| 输入 tokens 中位数 | 307 | 1,899 |

两组共同答对 41 题。严格评分下唯一差异是 `TA-GEO-05`。RAG 正确求得中点 (44/25, −33/25)，正文也明确写了对应选项 B，末尾用了来源说明且缺约定的独立答案行。保留冻结规则下的 41/42，并单独记录此题的人工数学复核结论。常规单选题在这次试跑中已接近满分，后续要用更具区分度的题验证 RAG 的作用。

RAG 每题均返回 8 条候选，合计 336 条。其中 189 条候选摘录含解析或答案标记，34 份回答含旧版来源标签。输入 tokens 中位数约为 Base 的 6.2 倍。候选数量和来源标签都不能直接作为引用正确率。

## 依据本轮结果的改进候选

1. **稳定答案和证据输出。** 把最终选项、推导和来源编号作为独立字段，评分分别记录数学正确率、格式合规率与引用质量。课程报告保留原始结果，避免靠修改规则追补旧分。
2. **减少低相关上下文和引导泄题。** 先把题干、条件和求解目标用于检索，比较固定 8 条与少量高相关证据。在 L1/L2 的侧栏隐藏含解答的摘录，校验徽标只显示状态。把相关度和保留数量的选择放到另设的验证题上，以固定题单做版本对照。
3. **扩展有区分度的评测，并补课程专项。** 增加带已知证据的复杂题、缺图或缺条件题、要求推导的解答题、跨轮追问和 32k 以上真实输入。用它们验收引用 F1、拒答、幻觉、多轮引导和长上下文，并针对结果决定是否接入混合检索。
