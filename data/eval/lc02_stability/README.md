# LC-02 三次稳定性复测

**路径推导 3/3 通过，网页公式排版 2/3 通过。** 当前版连续收到三次相同请求，各次都从原资料包和原始对话开始，不沿用上一条测试回答。四次正式请求按 LC-02、LC-02、LC-02、XD-05 顺序串行发送。逐条保留首答。两题的检索候选、顺序和实际参考文本均与上轮一致。

## LC-02

| 次数 | 实际输入 tokens | 四条路径加权 | 最终结果 | Chrome 公式排版 |
| --- | ---: | --- | --- | --- |
| 1 | 49,576 | 通过 | `1/1440` | 56 个公式节点，零渲染错误 |
| 2 | 49,576 | 通过 | `1/1440` | 38 个公式节点，零渲染错误 |
| 3 | 49,576 | 通过 | `1/1440` | 四项概率和结论以普通文本显示，零公式节点 |

三次都定位了 `LC-02-007`、`LC-02-043`、`LC-02-076`，原资料包完整进入模型请求。三份答案都根据每次剩余空位数计算四条有利路径的概率 `1/4`、`1/12`、`1/24`、`1/8`，相加得到 `1/2`。志愿者安排和乒乓球终局序列分别为 36 种和 20 种，过关后独立选择指定的两项，得到 `(1/2) × (1/36) × (1/20) = 1/1440`。

第三次整段算式使用 `1/4`、`(1/4)(1/3)=1/12` 等普通文本，没有 LaTeX 命令或定界符。当前补齐逻辑针对裸 LaTeX 命令，未把这些普通算式转换为 MathJax 公式。本次样本中数学推导全对，公式排版仍有一次退化。

## XD-05 回归

**通过。** 租车分项引用 `doc-010142`，算出最低租金 36,800 元。义卖分项引用 `doc-009674`，按剩余花无残值算得 100 天净收入 7,000 元。最低净支出为 **29,800 元**。页面渲染 33 个公式节点，零渲染错误。

## 验证记录

模型调用使用原题和原资料包。浏览器验证在 Chrome 中打开项目原页面，通过发送流程回放实际回包，检查 MathJax 3.2.2 生成的节点和分数。工作仅涉及评测脚本和结果。

[模型回包与输入审计](responses.json) · [Chrome 验证结果](browser_results.json) · [第三次的页面纯文本复核](browser_plain_text.json) · [页面回放数据](browser_fixtures.json) · [耗时](timing.json)

在仓库根目录执行以下命令可核对原请求以及重放已保存的浏览器用例。已知第三条没有排版为公式，浏览器检查会记录这一项失败。

```powershell
.venv/Scripts/python.exe -B scripts/eval_final_citation_acceptance.py --lc02-stability --audit-only
node scripts/eval_latex_browser.mjs 'C:/Program Files/Google/Chrome/Application/chrome.exe' lc02_stability
node scripts/eval_latex_browser.mjs 'C:/Program Files/Google/Chrome/Application/chrome.exe' lc02_stability --plain-text
```
