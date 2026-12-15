"""Non-destructive gaokao re-import. Keep v2 evidence keys in a separate mapping."""

import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
KG = DATA / "kg"
HEADER = re.compile(r"^###[ \t]*第[ \t]*(\d+)[ \t]*题([^\n]*)$", re.M)
SECTION = re.compile(r"^##[ \t]+(.+)$", re.M)
ANS = re.compile(r"\*\*答案[:：]?\s*(.*?)\*\*", re.S)
OPTION = re.compile(r"(?:^|\s)(?:[（(]([ABCD])[)）]|([ABCD])[．.、:：])")
SUB = re.compile(r"^[ \t]*(?:#+\s*)?[（(](\d{1,2})[）)]", re.M)
FIG = re.compile(
    r"如图|下图|图中|图示|右图|左图|图所示|图[甲乙]|下列图|图象可能|下列.*?图象|!\[|<img|示意图|流程图|程序框图|三视图|见图|如表"
)
UNCLEAR = re.compile(
    r"缺图|缺失|题面有误|原图|题干有误|无法确定答案|答案有误|官方答案有误|题目有误|原题有误|疑似有误|无法唯一确定|题面不完整"
)


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalized(text):
    return re.sub(r"\s+|\\(?:left|right|quad|qquad)\b", "", unicodedata.normalize("NFKC", text))


def clean(s):
    s = re.sub(r"<!--.*?-->|（(?:源\s*)?PDF\s*第\s*\d+\s*页）[:：]?", "", s, flags=re.S)
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+", " ", s)).strip()


def parse_paper(text, source):
    year = source.split("/")[1]
    meta = dict(re.findall(r"^(卷种|科类|year):[ \t]*(.*)$", text[:900], re.M))
    # A section break always ends the preceding item, even if it is the last in the paper.
    parts = re.split(r"(?=^##[ \t]+)", text, flags=re.M)
    for section in parts:
        title = SECTION.match(section)
        heading = title[1].strip() if title else ""
        hits = list(HEADER.finditer(section))
        for i, h in enumerate(hits):
            qno = h[1]
            body = section[h.end() : hits[i + 1].start() if i + 1 < len(hits) else len(section)]
            stem = re.search(
                r"\*\*题目\*\*\s*(?:[（(]\d+\s*分[）)])?[:：]?\s*(.*?)(?=\*\*解析\*\*|\*\*答案)", body, re.S
            )
            if not stem or not stem[1].strip():
                raise ValueError(f"缺题干 {source} #{qno}")
            question = clean(stem[1])
            answers = [clean(a) for a in ANS.findall(body) if a.strip()]
            sol = re.search(r"\*\*解析\*\*[:：]?\s*(.*?)(?=\*\*答案|$)", body, re.S)
            solution = clean(sol[1]) if sol else ""
            answer = "\n".join(answers)
            key = re.fullmatch(r"[\s$]*([A-D])[。．.\s$]*", answer)
            labels = [a or b for a, b in OPTION.findall(question)]
            single = bool(key and labels == list("ABCD") and not re.search("多选|多项选择", heading))
            if single:
                kind = "单选"
            elif re.search("多选|多项选择", heading) or (
                labels and re.fullmatch(r"[A-D、，, ]{2,}[。.]?", answer)
            ):
                kind = "多选"
            elif "填空" in heading or r"\_" in question or "___" in question:
                kind = "填空"
            elif "选择" in heading or labels == list("ABCD"):
                kind = "选择待核"
            elif "解答" in heading or len(answers) > 1 or re.search("求证|证明|试求|计算", question):
                kind = "解答"
            else:
                kind = "未定"
            flags = []
            if FIG.search(question):
                flags.append("图表")
            if UNCLEAR.search(question + solution):
                flags.append("需核原题")
            if not solution:
                flags.append("缺解析")
            if not answers:
                flags.append("缺答案")
            if len(answers) > 1 or ("1" in SUB.findall(question) and "2" in SUB.findall(question)):
                flags.append("多问")
            # Extract child units only for unambiguous aligned numbering. Retain parent context.
            subs = list(SUB.finditer(question))
            children = []
            if len(subs) == len(answers) > 1 and all(
                m[1] == str(j) and re.match(rf"[（(]{j}[)）]", a)
                for j, (m, a) in enumerate(zip(subs, answers, strict=True), 1)
            ):
                for j, m in enumerate(subs):
                    children.append(
                        dict(
                            number=j + 1,
                            stem=question[
                                m.end() : subs[j + 1].start() if j + 1 < len(subs) else None
                            ].strip(),
                            answer=answers[j],
                        )
                    )
            qid = f"Q{year}-" + digest(source + "#" + qno)[:16]
            yield dict(
                id=qid,
                year=year,
                exam=meta.get("卷种", Path(source).stem.replace("_含解析", "")),
                track=meta.get("科类", ""),
                source=source,
                qno=qno,
                qtype=kind,
                question=question,
                solution=solution,
                answers=answers,
                answer=answer,
                children=children,
                choice=key[1] if single else None,
                flags=flags,
                stem_hash=digest(normalized(question)),
            )


def load_questions():
    original = DATA / "processed/documents.jsonl"
    old = {}
    ids = defaultdict(list)
    with original.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            d = json.loads(line)
            if d["type"] != "question":
                continue
            old[d["source"], d["qno"]] = f"doc-{i:06d}"
            ids[d["id"]].append(d["question"])
    questions = []
    for path in sorted((DATA / "raw/gaokao").glob("*/*_含解析.md")):
        source = path.relative_to(DATA / "raw").as_posix()
        for q in parse_paper(path.read_text(encoding="utf-8-sig"), source):
            q["doc_id"] = old.pop((source, q["qno"]), None)
            questions.append(q)
    if not questions or old or len({q["id"] for q in questions}) != len(questions):
        raise ValueError(f"题目键重复或原始语料不全，未匹配旧题 {len(old)}")
    return questions, dict(
        v2_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
        v2_duplicate_ids=sum(len(v) > 1 for v in ids.values()),
        v2_conflicting_ids=sum(len(set(v)) > 1 for v in ids.values()),
        total=len(questions),
        restored=sum(q["doc_id"] is None for q in questions),
        multi_answer=sum(len(q["answers"]) > 1 for q in questions),
        aligned_children=sum(len(q["children"]) for q in questions),
        qtypes=Counter(q["qtype"] for q in questions),
        flags=Counter(t for q in questions for t in q["flags"]),
        unique_stems=len(set(q["stem_hash"] for q in questions)),
    )
