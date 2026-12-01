"""数据清洗 + 分块：data/raw -> data/processed/documents.jsonl

- gaokao: 每道高考真题 = 一条文档（题目+解析+答案+元数据）
- knowledge/math-atlas: 每个知识点小节 = 一条文档

用法：
    python scripts/prepare_data.py
"""
import json
import re
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
OUT_DIR = BASE_DIR / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- 通用
def clean_text(t: str) -> str:
    if not t:
        return ""
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    # 去掉图片 / 链接（保留链接文字）
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", t)
    t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", t)
    # 连续空行压缩
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def parse_frontmatter(text: str):
    meta = {}
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) >= 3:
            for line in parts[1].splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip()] = v.strip()
            return meta, parts[2]
    return meta, text


# ---------------------------------------------------------------- 高考真题
def split_by_question(body: str):
    """按 '### 第 N 题' 切分，返回 [(题号, 内容), ...]"""
    parts = re.split(r"(?m)^###\s*第\s*(\d+)\s*题\s*$", body)
    items = []
    for i in range(1, len(parts), 2):
        num = parts[i]
        content = parts[i + 1] if i + 1 < len(parts) else ""
        items.append((num, content))
    return items


def extract_qa(content: str):
    """从一道题的块里抽 题目 / 解析 / 答案。"""
    question = solution = answer = ""

    m = re.search(r"\*\*题目\*\*[:：]?\s*(.*?)(?=\*\*解析\*\*|\*\*答案)", content, re.S)
    if m:
        question = m.group(1)

    m = re.search(r"\*\*解析\*\*[:：]?\s*(.*?)(?=\*\*答案|$)", content, re.S)
    if m:
        solution = m.group(1)

    m = re.search(r"\*\*答案[:：]?\s*(.*?)\*\*", content, re.S)
    if m:
        answer = m.group(1)
    if not answer:
        m = re.search(r"答案[:：]\s*([A-D])", content)
        if m:
            answer = m.group(1)

    return clean_text(question), clean_text(solution), clean_text(answer)


def parse_gaokao():
    docs = []
    gdir = RAW_DIR / "gaokao"
    if not gdir.exists():
        print("[warn] gaokao 目录不存在")
        return docs

    for year_dir in sorted(p for p in gdir.iterdir() if p.is_dir()):
        for f in sorted(year_dir.glob("*_含解析.md")):
            text = f.read_text(encoding="utf-8", errors="ignore")
            meta, body = parse_frontmatter(text)
            year = str(meta.get("year") or year_dir.name)
            exam = meta.get("卷种", "")

            # 兜底：没有 YAML frontmatter 时，从文件名/标题推 exam
            if not exam:
                m = re.match(r"^\d{4}_数学真题_(.+?)_含解析\.md$", f.name)
                if m:
                    exam = m.group(1)
                else:
                    m2 = re.search(r"（(.+?)）", body[:300])
                    if m2:
                        exam = m2.group(1)

            # 按 '## 题型' 切，拿到题型
            sections = re.split(r"(?m)^##\s+", body)
            for sec in sections:
                lines = sec.splitlines()
                if not lines:
                    continue
                qtype = lines[0].strip()
                sec_body = "\n".join(lines[1:])
                for num, content in split_by_question(sec_body):
                    q, sol, ans = extract_qa(content)
                    if not q or len(q) < 5:
                        continue
                    docs.append({
                        "id": f"gaokao-{year}-{exam}-{num}",
                        "type": "question",
                        "question": q,
                        "solution": sol,
                        "answer": ans,
                        "text": f"【题目】{q}\n【解析】{sol}\n【答案】{ans}",
                        "year": str(year),
                        "exam": exam,
                        "qtype": qtype,
                        "qno": num,
                        "source": f"gaokao/{year_dir.name}/{f.name}",
                    })
    return docs


# ---------------------------------------------------------------- 知识点
def parse_knowledge():
    docs = []
    html_path = RAW_DIR / "knowledge" / "math-atlas" / "index.html"
    if not html_path.exists():
        print("[warn] math-atlas index.html 不存在，跳过知识点")
        return docs

    try:
        from lxml import html as LH
    except ImportError:
        print("[warn] 未安装 lxml，跳过知识点")
        return docs

    tree = LH.parse(str(html_path))
    root = tree.getroot()
    for bad in root.xpath("//script|//style|//nav"):
        p = bad.getparent()
        if p is not None:
            p.remove(bad)

    headings = root.xpath("//h1|//h2|//h3|//h4")
    for idx, h in enumerate(headings):
        title = clean_text(h.text_content() or "")
        if not title:
            continue
        collected = []
        sib = h.getnext()
        while sib is not None and sib.tag not in ("h1", "h2", "h3", "h4"):
            collected.append(sib.text_content())
            sib = sib.getnext()
        text = clean_text("\n".join(collected))
        if len(text) < 30:
            continue
        docs.append({
            "id": f"knowledge-{idx}",
            "type": "knowledge",
            "question": "",
            "solution": "",
            "answer": "",
            "text": f"【知识点】{title}\n{text}",
            "year": "",
            "exam": "",
            "qtype": "知识点",
            "qno": "",
            "source": "knowledge/math-atlas/index.html",
        })
    return docs


# ---------------------------------------------------------------- main
def main():
    gaokao_docs = parse_gaokao()
    knowledge_docs = parse_knowledge()
    docs = gaokao_docs + knowledge_docs

    out = OUT_DIR / "documents.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    # 统计
    q_count = len(gaokao_docs)
    k_count = len(knowledge_docs)
    print(f"gaokao questions : {q_count}")
    print(f"knowledge chunks : {k_count}")
    print(f"total            : {len(docs)}")
    print(f"output           : {out}")

    if q_count:
        by_year = {}
        for d in gaokao_docs:
            by_year[d["year"]] = by_year.get(d["year"], 0) + 1
        print("按年份：", dict(sorted(by_year.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
