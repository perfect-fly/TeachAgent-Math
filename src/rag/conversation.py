"""Small, deterministic conversation context for the stepwise tutor."""
import re

RESET = re.compile(r"^(?:我们)?(?:现在)?(?:换(?:一)?道题|下一题|另(?:一)?道题|新(?:的)?题目|重新开始)(?:[：:，,。！!\s]|$)")
STANDALONE = re.compile(r"^(?:已知|设|给定|考虑|求解|计算下列|证明下列|某(?:班|厂|校|人|地区)|在.{1,20}中[，,])")
CONTINUATION = re.compile(r"^(?:那|所以|这里|这一步|为什么|接下来|继续|如果改|如果把|我(?:的|已经|算|写|做|想|上一步)|只(?:求|看|讲|提示)|能否|请(?:继续|只|把|给|直接))")
WORD_BOUNDARY = re.compile(r"\s+")


def starts_problem(text):
    return bool(RESET.search(text) or (STANDALONE.search(text) and len(text) >= 16))


def active_context(question, history):
    """Return recent valid turns plus older student facts since the last reset."""
    valid = [
        {"role": item["role"], "content": item["content"].strip()}
        for item in (history or [])
        if isinstance(item, dict) and item.get("role") in ("user", "assistant")
        and isinstance(item.get("content"), str) and item["content"].strip()
    ]
    if starts_problem(question.strip()):
        return [], [], ""
    for index in range(len(valid) - 1, -1, -1):
        if valid[index]["role"] == "user" and starts_problem(valid[index]["content"]):
            valid = valid[index:]
            break
    first_user = next((turn["content"] for turn in valid if turn["role"] == "user"), "")
    recent = valid[-6:]
    recent_student = {turn["content"] for turn in recent if turn["role"] == "user"}
    older = list(dict.fromkeys(
        turn["content"] for turn in valid[:-6]
        if turn["role"] == "user" and turn["content"] not in recent_student
    ))
    # Keep the problem and older student amendments; never retain stale assistant guesses here.
    return recent, older, first_user


def retrieval_query(question, anchor):
    """Ground short continuations without replacing the student's actual question."""
    if not anchor or not (len(question) <= 18 or CONTINUATION.search(question)):
        return question
    anchor = WORD_BOUNDARY.sub(" ", anchor).strip()
    return f"{question}\n原题：{anchor[:360]}"
