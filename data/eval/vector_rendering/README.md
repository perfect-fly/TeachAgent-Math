# O-LC-02 向量公式排版复测

O-LC-02 的原始 Qwen 回包在点积等式两侧省略了 LaTeX 定界符。格式化器此前没识别向量箭头命令，将两个箭头和点积拆开包裹。现在将向量命令纳入已有的公式识别规则，给完整的 $\overrightarrow{BA}\cdot\overrightarrow{BO}=0$ 加一对定界符。有定界符的向量公式继续按原样处理。

将同一原始回包交给当前讲题渲染器，再通过本机无头 Chrome 在原页面加载。逐字比较确认，改动只发生在 A 项的点积等式，其余文本、资料包编号、步骤引用和最终值 $13.5=27/2$ 都与原回包一致。 [前后对照](replay.json) · [网页测试结果](browser_results.json)

网页测试 4/4 通过。O-LC-02 的整条点积算式作为一个 MathJax 公式显示，三条引用均在对应步骤。已有向量定界符、CT-02 三角公式和 LC-02 分数公式也通过页面回归。72 项离线测试通过。

从项目根目录运行 scripts/eval_vector_rendering.py 生成回放，再用 scripts/eval_latex_browser.mjs 的 vector_rendering 题组进行页面测试。
