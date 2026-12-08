# 补充方差与贝叶斯知识后的讲题复测

2026 年 12 月 5 日。原索引的 12,550 条文档全部保留，在其副本追加两条通用知识。用补充前后的混合检索配置对照同一批 8 道开放题。两条新证据都在对应题的前 8 里找到，也都被回答正确引用到具体推导步骤。

## 入库内容

| 新证据 | 公式、条件与推导 | 原创例题 |
| --- | --- | --- |
| [`doc-012550` 方差更新与合并](../../knowledge/variance-update.md) | 由均值和总体方差还原总和及平方和，推导追加单个值、合并两组的方差，说明分母为数据个数减一时怎样换算。 | 合并两条灌装线的测量摘要，计算总方差并分离组间均值差的贡献。 |
| [`doc-012551` 条件概率与贝叶斯反推来源](../../knowledge/bayes-source.md) | 在来源互斥且穷尽、观测概率为正的条件下，用联合概率和全概率公式推出后验，说明如何处理分档观测和条件独立。 | 已知展馆访客的停留档位，用三种入馆方式推断后验分布，比较最可能的来源。 |

两道例题分别使用分组合并和多来源分档观测。现有测试题的求解目标、数据与结构均未写入知识条目。例题与归档的 12,535 道题、42 道独立答题题单、60 道独立检索题、20 道开发题及本轮 8 道讲题的最近文本相似度最高为 0.064，低于此前使用的 0.62 复核阈值。查重使用规范化、换数字和三元组 Dice，也核对了最相近的题面和求解目标。[查重记录](overlap_audit.json)

## 同题复测结果

仍通过 `/api/chat` 讲解模式调用，使用原问题、空历史、相同证据提示与混合检索策略。生成模型报告为 `deepseek-flash`，温度 0.3，复测关闭 SymPy。对照使用上一轮同一混合配置的回答，程序核对了题单、运行配置和讲题代码摘要。新索引共 12,552 条，服务重开时逐条检查了原文和元数据。

| 目标题 | 补库前 | 补库后 | 引用原文复核 |
| --- | --- | --- | --- |
| `TEACH-07` 检测结果反推来源 | 回答正确，未标注证据。 | 新贝叶斯条目排第 **8** 并被引用。 | 引用紧跟后验的推导，说明分子为甲来源的概率贡献，分母为两种来源的贡献之和。与条目的公式适用条件一致。 |
| `TEACH-08` 由均值和方差恢复新增测量值 | 回答正确，前 8 有部分相关的方差例题，回答未标注证据。 | 新方差条目排第 **1** 并被引用。 | 引用用于两次从均值和方差还原原始平方和，也用于说明样本方差分母下的对应公式。 |

其余 6 题的前 8 证据 ID 和顺序与补库前完全一致，两条新资料都没有进入它们的候选。这 6 题的生成仍有波动。比如骰子题的前 8 完全相同，却对题面「此条件」采用了另一种解释。两道目标题补库前后都按预设答对，本轮新增收益是能核对关键公式的来源。

- [入库条目、ID 与索引摘要](knowledge_manifest.json)
- [8 道题补库前后的逐题检索与引用](evidence_comparison.json)
- [新增索引上的 8 份实际回答](responses.json)
- [补库前的同题回答](../teaching_retrieval/responses.json)

## 本机复现与使用

从项目根目录运行。新索引放在 `data/processed/teaching_knowledge_chroma_ascii`，原索引保留。`build` 使用本地 BGE-M3 仅给两条新增内容编码，检查索引后写入摘要。`retest` 使用原题单及已配置的 DeepSeek。重复运行时保留配置相同的成功回答。

```powershell
subst Q: (Get-Location).Path
if ($LASTEXITCODE -ne 0) { throw 'Cannot create the Q: mapping' }
try {
    $env:EMBEDDING_DEVICE = 'cuda'
    $env:EMBEDDING_PRECISION = 'bfloat16_autocast'
    $env:HF_HUB_OFFLINE = '1'
    $index = 'Q:/data/processed/teaching_knowledge_chroma_ascii'
    .\.venv\Scripts\python.exe -B scripts/eval_teaching_knowledge.py build --index-dir $index
    if ($LASTEXITCODE -ne 0) { throw 'Knowledge build failed' }
    .\.venv\Scripts\python.exe -B scripts/eval_teaching_knowledge.py retest --index-dir $index
} finally {
    subst Q: /D
}
```

要在讲题页使用新知识，在同一 Q 盘映射和精度配置下设置 `$env:CHROMA_DIR = $index`，然后运行 `.\.venv\Scripts\python.exe -B run.py`，选择「混合检索加重排」。
