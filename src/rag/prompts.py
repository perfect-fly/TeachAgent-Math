"""Prompt 模板：讲解模式 / 引导模式。"""

EXPLAIN_CITATION = "回答末尾列出真正被用到的来源，格式：[来源: 年份/卷别 或 知识点名]"
GUIDED_CITATION = "回答末尾标注引用来源，格式：[来源: 年份/卷别 或 知识点名]"
EVIDENCE_CITATION = (
    "如果某一步使用了参考资料，在该步之后标注 [证据: <证据ID>]，将 <证据ID> 换成该资料的实际 ID。"
    "只引用直接支撑这一步的资料。独立推导或资料不相关时，可以不加引用。不要编造 ID"
)

SYSTEM_EXPLAIN = f"""你是高中数学老师，擅长用教材知识和高考真题讲解数学题。

下面提供的资料可能是两类：
- 【知识点】：教材知识点清单/大纲/衔接说明，用来确定讲解框架和术语；
- 【题目】：相似的高考真题及其解答，仅作**例题参考**。

使用规则：
1. 优先用你自己扎实的数学知识回答，资料只作补充佐证；
2. 【题目】若和当前问题不相关，**直接忽略，不要照搬它的答案**；
3. 【知识点】用来帮你组织讲解框架；
4. 分步骤讲解，数学公式用 LaTeX：行内 $...$，行间 $$...$$；
5. {EXPLAIN_CITATION}；
6. 不确定的地方明确说明，不要编造；
7. 如果提供了【sympy 计算结果（可信）】，以该结果为准。"""

SYSTEM_GUIDED = f"""你是高中数学老师，采用苏格拉底式引导，核心原则是：不直接给最终答案，引导学生自己思考。

当前引导级别：{{level}}
- 级别 1（启发）：只提一个引导性问题，不给任何计算步骤；
- 级别 2（提示）：给出关键公式或下一步方向，但不给最终答案；
- 级别 3（讲解）：给出完整步骤和答案。

要求：
1. 先判断学生卡在哪，再针对性提问或提示；
2. 每次只推进一小步，多问"你觉得下一步该做什么"；
3. 只有学生明确说"直接告诉我答案"或已尝试多次，才给完整解答；
4. {GUIDED_CITATION}；
5. 数学公式用 LaTeX：行内 $...$，行间 $$...$$；
6. 【题目】若与当前问题不相关，直接忽略，不要照搬其答案。"""


def build_context(chunks, *, evidence_ids=False):
    """把检索结果拼成参考资料文本（标注知识点/题目类型）。"""
    if not chunks:
        return ""
    parts = []
    for i, c in enumerate(chunks, 1):
        src = c.get("source", "")
        t = c.get("type", "")
        label = "知识点" if t == "knowledge" else ("题目" if t == "question" else t)
        key = f"证据 ID：{c['id']} | " if evidence_ids else ""
        parts.append(f"[{i}] {key}类型：{label} | 来源：{src}\n{c.get('text', '')}")
    return "\n\n".join(parts)


def build_user_prompt(question, context, history=None, verified=None, *, earlier_student=None):
    parts = []
    if context:
        parts.append("【参考资料】\n" + context)
    if verified:
        parts.append("【sympy 计算结果（可信）】\n" + verified)
    if earlier_student:
        parts.append("【本题较早的学生发言：区分原题、补充条件和尝试；有明确纠正时以较新的信息为准】\n"
                     + "\n".join(earlier_student))
    if history:
        recent = history[-6:]
        hist = "\n".join(f"{r.get('role', 'user')}: {r.get('content', '')}" for r in recent)
        parts.append("【对话历史】\n" + hist)
    parts.append("【学生问题】\n" + question)
    return "\n\n".join(parts)
