"""Resolve explicitly named exam questions against the existing document metadata."""

import re
from dataclasses import dataclass
from unicodedata import normalize


REGIONS = (
    "北京|天津|上海|重庆|河北|山西|辽宁|吉林|黑龙江|江苏|浙江|安徽|福建|江西|山东|河南|湖北|湖南|广东|"
    "海南|四川|贵州|云南|陕西|甘肃|青海|内蒙古|广西|宁夏|新疆|西藏"
)
PAPER = (
    rf"(?:普通\s*高考\s*)?(?:春季\s*)?(?:{REGIONS}|"
    r"(?:全国新课标|全国|新高考|新课标|大纲)(?:\s*卷)?\s*(?:\d+|III|II|I|[一二三甲乙丙]|大纲)?)"
    r"(?:[\s·]*(?:春季|卷|文科?|理科?|数学))*"
)
REFERENCE = re.compile(rf"(?<!\d)(?P<year>\d{{4}})\s*(?:年\s*)?(?P<paper>{PAPER})\s*第\s*(?P<number>\d+)\s*题", re.I)
NATIONAL_NUMBER = re.compile(r"(全国(?:新课标)?|新高考|新课标)(III|II|I|[一二三])$", re.I)
NUMBERS = {"I": "1", "II": "2", "III": "3", "一": "1", "二": "2", "三": "3"}
FILE_TRACK = re.compile(r"([文理])(?:科)?(?:_含解析)?\.[a-z]+$", re.I)
OPTIONS = re.compile(r"(?:^|[\s-])[（(]A[）)]", re.I)


@dataclass(frozen=True)
class ExamReference:
    year: str
    paper: str
    track: str
    number: str
    label: str


def paper_key(title):
    compact = re.sub(r"\s+|[·・]|普通高考|数学|卷|科", "", normalize("NFKC", title))
    track = compact[-1] if compact.endswith(("文", "理")) else ""
    if track:
        compact = compact[:-1]
    if compact.endswith("春季"):
        compact = "春季" + compact.removesuffix("春季")
    paper = NATIONAL_NUMBER.sub(lambda match: match[1] + NUMBERS[match[2].upper()], compact)
    return paper, track


def exam_references(query):
    return tuple(dict.fromkeys(
        ExamReference(match["year"], *paper_key(match["paper"]), str(int(match["number"])), match[0])
        for match in REFERENCE.finditer(normalize("NFKC", query))
    ))


def _matches(reference, metadata):
    if str(metadata.get("year", "")) != reference.year or str(metadata.get("qno", "")) != reference.number:
        return False
    file_track = FILE_TRACK.search(metadata.get("source", ""))
    for alias in metadata.get("exam", "").split("/"):
        paper, track = paper_key(alias)
        track = track or (file_track[1] if file_track else "")
        if paper == reference.paper and (not reference.track or reference.track == track):
            return True
    return False


def _stem_key(text):
    # A duplicated question can appear in both tracks with different TeX formatting.
    stem = text.split("【解析】", 1)[0].split("【答案】", 1)[0].removeprefix("【题目】")
    stem = OPTIONS.split(normalize("NFKC", stem), maxsplit=1)[0]
    stem = re.sub(r"\\(?:mathrm|left|right)\b", "", stem)
    return re.sub(r"[^\w()\[\]+*/^=<>≤≥−-]", "", stem)


def find_exam_documents(collection, references):
    years = sorted({reference.year for reference in references})
    numbers = sorted({reference.number for reference in references})
    page = collection.get(where={"$and": [{"type": "question"}, {"year": {"$in": years}}, {"qno": {"$in": numbers}}]},
                          include=["documents", "metadatas"])
    rows = list(zip(page["ids"], page["documents"], page["metadatas"], strict=True))
    found = {}
    for reference in references:
        matches = [(key, text, meta) for key, text, meta in rows if _matches(reference, meta)]
        if not matches or len({_stem_key(text) for _, text, _ in matches}) > 1:
            continue
        key, text, meta = min(matches, key=lambda row: row[0])
        chunk = found.setdefault(key, {**meta, "id": key, "text": text, "distance": None, "exam_matches": []})
        chunk["exam_matches"].append(reference.label)
    return list(found.values())
