"""把 guided_dialogues.jsonl 转成 SFT chat messages 格式（能力对齐数据）。

- 训练目标是"教师"，所以 assistant = 教师，user = 学生
- system 给苏格拉底教学指令
- 输出：data/sft/capability_train.jsonl / capability_val.jsonl
"""
import json
import random
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
SFT = BASE / "data" / "sft"

SYSTEM = (
    "你是一位高中数学苏格拉底式教师。你的目标是通过提问和提示，引导学生自己思考、自己得出答案，"
    "不要直接给出最终答案。根据学生的困惑类型调整引导方式。数学公式用 LaTeX（行内 $...$，行间 $$...$$）。"
)


def to_messages(d):
    msgs = [{"role": "system", "content": SYSTEM}]
    turns = d.get("dialogues") or []
    q = d.get("question", "")
    # 确保以 user 开头
    if turns and turns[0].get("role") == "teacher":
        msgs.append({"role": "user", "content": f"老师，我想弄懂这道题：{q}"})
    for t in turns:
        role = "assistant" if t.get("role") == "teacher" else "user"
        content = (t.get("content") or "").strip()
        if content:
            msgs.append({"role": role, "content": content})
    return msgs


def main():
    rows = [json.loads(l) for l in (SFT / "guided_dialogues.jsonl").open(encoding="utf-8")]
    random.seed(42)
    random.shuffle(rows)
    n_val = max(1, int(len(rows) * 0.1))
    val, train = rows[:n_val], rows[n_val:]

    def write(path, items):
        with path.open("w", encoding="utf-8") as f:
            for d in items:
                f.write(json.dumps({
                    "messages": to_messages(d),
                    "meta": {"source_id": d.get("_source_id"), "confusion_type": d.get("confusion_type")},
                }, ensure_ascii=False) + "\n")

    write(SFT / "capability_train.jsonl", train)
    write(SFT / "capability_val.jsonl", val)
    print(f"capability: total={len(rows)}, train={len(train)}, val={len(val)}")
    # 统计轮数
    lens = [len(to_messages(d)) for d in rows]
    print(f"messages 平均条数: {sum(lens)/len(lens):.1f}, 范围 {min(lens)}~{max(lens)}")


if __name__ == "__main__":
    main()
