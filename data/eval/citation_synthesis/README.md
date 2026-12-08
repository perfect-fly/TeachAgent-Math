# 合成步骤引用复测

完整讲解先在直接使用资料的步骤标注证据。末步只使用前文已推出的结果做差、求比或换算时，留空 `evidence_ids`。同一份资料直接支撑多个分项时，各分项保留引用。末步从资料引入新的数据、条件、公式或方法时，仍引用相应资料。 [讲解提示](../../../src/rag/teaching.py)

## 六道冻结题

本轮重跑原来的 CT-01 至 CT-06。题面、实际服务模型、检索候选及顺序、送入模型的检索参考文本与上轮一致。六题首答均可展示，未触发重写。按原口径，对首答的「题目、语义步骤、证据 ID」做微平均。

| 轮次 | 准确率 | 召回率 | F1 | 命中 | 多引 | 漏引 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 上轮 | 76.9% | 83.3% | 80.0% | 10 | 3 | 2 |
| 本轮 | 100.0% | 83.3% | 90.9% | 10 | 0 | 2 |

| 题目 | 本轮命中 | 多引变化 | 本轮漏引 |
| --- | ---: | ---: | --- |
| CT-01 | 2 | 1 → 0 | 无 |
| CT-02 | 2 | 2 → 0 | 无 |
| CT-03 | 1 | 0 → 0 | B 项 `doc-010463` 未进入检索前 8 |
| CT-04 | 2 | 0 → 0 | 无 |
| CT-05 | 2 | 0 → 0 | 无 |
| CT-06 | 1 | 0 → 0 | A 项 `doc-012450` 未进入检索前 8 |

全部 10 条已检索到的必引证据仍在对应推导，逐项对照无新增漏引。CT-01 的两次标准化仍分别引用 `doc-012438`，最后只计算 `2 − (−1) = 3`。CT-02 海测推导引用 `doc-010692`，山高推导引用 `doc-010237`，最后一步只用 5556 米和 150 米求比值。

[上轮验收](../final_acceptance/README.md) · [逐题指标](metrics.json) · [逐步判分](review.json) · [首答及实际输入](responses.json)

## CT-02 页面公式

Chrome 在实际项目页面回放首答，点 B 的坐标等式、正弦定理等式链、山高计算以及最终 `5556 ÷ 150 = 37.04` 都完整显示。23 个公式节点均正常渲染，无 MathJax 错误。断言逐步引用时，两条证据均在对应推导中出现，合成步无引用。CT-01 页面和历史三角函数拆分片段也通过回放。

当前首答有一处几何措辞错误，把斜距 `AC = 100√2` 称为水平距离。水平距离实际为 `AB = 100` 米，正弦定理里使用的 `AC = 100√2` 及最终结果均正确。

[Chrome 检查记录](browser_results.json) · [页面回放数据](browser_fixtures.json)

## 复核命令

```powershell
.venv/Scripts/python.exe -B scripts/eval_final_citation_acceptance.py --citation-synthesis --audit-only
.venv/Scripts/python.exe -B scripts/eval_final_citation_acceptance.py --citation-synthesis --score
node scripts/eval_latex_browser.mjs 'C:/Program Files/Google/Chrome/Application/chrome.exe' citation_synthesis
```
