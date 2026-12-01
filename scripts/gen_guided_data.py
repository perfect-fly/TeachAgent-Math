"""放大生成中文引导对话：400 题 × 5 类困惑 = 2,000 条。

用法：python scripts/gen_guided_data.py [题目数=400]
- 分层抽样：选择/填空/解答
- 骨架：SocraTeach 5 类困惑 + 教师动作序列
- few-shot：英文高质量对话
- 输出：data/sft/guided_dialogues.jsonl
"""
import json
import random
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

from openai import OpenAI  # noqa: E402

from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL  # noqa: E402

OUT = BASE / "data" / "sft"
OUT.mkdir(parents=True, exist_ok=True)
llm = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
MODEL = DEEPSEEK_MODEL
N_QUESTIONS = int(sys.argv[1]) if len(sys.argv) > 1 else 400

TYPES = [
    ("(1) 不懂定义/概念", "教师先问学生对该概念的理解 → 学生答错或说不上来 → 教师给出定义/公式提示 → 学生复述 → 教师确认 → 推进到解题"),
    ("(2) 理解错题意", "教师让学生先读题、说出已知和所求 → 学生理解错 → 教师用提问纠正理解 → 学生重述题意 → 推进"),
    ("(3) 计算错误", "学生给出一个错误计算 → 教师问是哪一步出的问题 → 给验算提示 → 学生自己改正 → 教师确认"),
    ("(4) 基础差/需要再讲", "学生说不会 → 教师把问题拆成小步 → 问第一步该做什么 → 学生尝试 → 教师肯定并推进下一步"),
    ("(5) 问为什么", "学生问\"为什么\" → 教师反问原理/让学生猜 → 学生尝试回答 → 教师补充并举例 → 推进到解题"),
]


def qgroup(d):
    t = d.get("qtype") or ""
    if "选择" in t:
        return "选择"
    if "填空" in t:
        return "填空"
    if "解答" in t:
        return "解答"
    return "其他"


def load_questions(n):
    groups = defaultdict(list)
    for line in (BASE / "data" / "processed" / "documents.jsonl").open(encoding="utf-8"):
        d = json.loads(line)
        if d.get("type") != "question":
            continue
        q = (d.get("question") or "").strip()
        sol = (d.get("solution") or "").strip()
        ans = (d.get("answer") or "").strip()
        if not ans or len(sol) < 50 or len(q) < 30 or len(q) > 400:
            continue
        groups[qgroup(d)].append(d)
    random.seed(42)
    total = sum(len(v) for v in groups.values())
    picked = []
    for g, lst in groups.items():
        k = max(1, round(n * len(lst) / total))
        picked += random.sample(lst, min(k, len(lst)))
    random.shuffle(picked)
    return picked[:n]


def load_fewshot():
    p = BASE / "data" / "raw" / "socratic" / "data" / "SocraTeach_multi.json"
    if not p.exists():
        return ""
    data = json.loads(p.read_text(encoding="utf-8"))
    examples = []
    for v in data.values():
        ds = v.get("dialogues")
        if not isinstance(ds, dict):
            continue
        for key, turns in ds.items():
            if not isinstance(turns, list) or len(turns) < 2:
                continue
            lines = []
            for t in turns:
                if isinstance(t, dict) and t.get("system"):
                    lines.append("Teacher: " + str(t["system"])[:200])
                if isinstance(t, dict) and t.get("user"):
                    lines.append("Student: " + str(t["user"])[:200])
            if len(lines) >= 3:
                examples.append("\n".join(lines))
            if len(examples) >= 3:
                return "\n\n---\n\n".join(examples)
        if examples:
            return "\n\n---\n\n".join(examples)
    return ""


def gen_one(question_doc, ctype, skeleton, fewshot):
    prompt = f"""你是高中数学苏格拉底式教师。请针对下面这道高考题，与一个【{ctype}】类型的学生进行多轮引导对话。

【题目】{question_doc['question']}
【标准答案】{question_doc.get('answer', '')}
【解析】{question_doc.get('solution', '')[:800]}

【学生困惑类型】{ctype}
【必须遵循的教师动作序列（骨架）】{skeleton}

【高质量英文参考对话（模仿其"提问-提示-推进"风格，但你必须用中文生成）】
{fewshot[:1600]}

【硬性要求】
1. 全程中文，数学公式用 LaTeX（行内 $...$，行间 $$...$$）；
2. 教师必须"引导"：先提问、给提示，不能一上来就报答案；
3. 学生要真实：会困惑、会犯错，不要一下子就会；
4. **对话总轮数严格控制在 6~10 轮（教师+学生合计）**；
5. 最终学生能自己说出正确答案；
6. 只输出 JSON（不要 markdown 代码块）：
{{"question": "...", "confusion_type": "...", "dialogues": [{{"role": "teacher", "content": "..."}}, {{"role": "student", "content": "..."}}, ...], "final_answer": "..."}}"""
    for attempt in range(2):
        try:
            resp = llm.chat.completions.create(
                model=MODEL, messages=[{"role": "user", "content": prompt}], temperature=0.7, max_tokens=2200
            )
            txt = (resp.choices[0].message.content or "").strip()
            txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.S).strip()
            m = re.search(r"\{.*\}", txt, re.S)
            if m:
                return json.loads(m.group(0))
        except Exception:  # noqa: BLE001
            time.sleep(1)
    return None


def norm(s):
    return re.sub(r"[\s$\\{}()（）,，。.；;]", "", str(s or ""))


def check(d, qdoc):
    if not d or not isinstance(d.get("dialogues"), list):
        return False, "no dialogues"
    turns = d["dialogues"]
    if not (3 <= len(turns) <= 16):
        return False, f"turns={len(turns)}"
    roles = [t.get("role") for t in turns if isinstance(t, dict)]
    if "teacher" not in roles or "student" not in roles:
        return False, "roles"
    return True, "ok"


def main():
    questions = load_questions(N_QUESTIONS)
    fewshot = load_fewshot()
    jobs = [(q, t[0], t[1]) for q in questions for t in TYPES]
    print(f"questions={len(questions)}, total dialogues={len(jobs)}, few-shot={len(fewshot)}", flush=True)

    results = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(gen_one, q, ctype, sk, fewshot): (q, ctype) for q, ctype, sk in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            q, ctype = futs[f]
            try:
                d = f.result()
            except Exception:  # noqa: BLE001
                d = None
            if d and check(d, q)[0]:
                d["_source_id"] = q["id"]
                d["_meta"] = {"year": q.get("year"), "exam": q.get("exam"), "qtype": q.get("qtype"), "source": q.get("source")}
                results.append(d)
            if i % 200 == 0:
                print(f"  generated {i}/{len(jobs)}  ({time.time() - t0:.0f}s)", flush=True)

    out = OUT / "guided_dialogues.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for d in results:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"\n完成: 生成有效 {len(results)} / {len(jobs)} 条, 用时 {time.time() - t0:.0f}s", flush=True)
    print("saved:", out, flush=True)


if __name__ == "__main__":
    main()
