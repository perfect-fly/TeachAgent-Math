"""Recognize user-reserved quantities and explicit numerical disclosures in Chinese."""

import re
from unicodedata import normalize
from .conversation import starts_problem

SELF = re.compile(
    r"(?:我(?:还|再|稍后)?(?:想|要|会|来|打算|准备)?|留给我|让我|想)自己(?:来)?(?:计算|求出|算出|写出|推导|完成|算|写|求|做|推|列)"
)
RELEASE = re.compile(
    r"^(?:现在|这次)?(?:请)?(?:直接)?(?:给我|告诉我|给出|展示)(?:完整解答|完整答案|完整解法|最终答案)"
)


def clean(text):
    return re.sub(r"[\s$]|\\(?:left|right|[,;!()\[\]])", "", normalize("NFKC", text)).replace("−", "-")


def targets(query):
    names = []
    for clause in re.split(r"[,。!?;:]", clean(query)):
        m = SELF.search(clause)
        if not m:
            continue
        part = re.sub(r"(?:一下)?(?:就行|就好|吧|了)?$", "", clause[m.end() :]) or clause[: m.start()]
        part = re.sub(r"^(?:最后的?|最终的?|剩下的?|至于|完整的?|关于|这个|的)", "", part)
        for name in re.split(r"(?<!总)(?<!平方)和(?=.)|[与及、]", part):
            name = re.sub("一下$|的值$|就好$|就行$", "", name)
            if name not in ("这个", "其他", "剩下", "后面", "接下来", "一下") and re.fullmatch(
                r"[\u4e00-\u9fffA-Za-z0-9]{2,32}|[a-zA-Z]", name
            ):
                names.append(name)
    return list(dict.fromkeys(names))[:16]


def update_reserved(prior, query):
    if starts_problem(query.strip()) or RELEASE.match(clean(query)):
        prior = []
    return list(dict.fromkeys([*prior, *targets(query)]))[-16:]


def history_reserved(history):
    prior = []
    for msg in history or []:
        if isinstance(msg, dict) and msg.get("role") == "user" and isinstance(msg.get("content"), str):
            prior = update_reserved(prior, msg["content"][:16000])
    return prior


# Read the assertion immediately following the noun. Do not consume a later, unrelated quantity.
FORMULA = re.compile(
    r"(?:的值|的大小|的结果)?(?:计算得|可得|等于|约为|就是|应为|是|为|:)?(?:[A-Za-zπ\\{}_^()+*/\d.-]{1,56}=|=)?[+-]?(?:\d|[.(\[]-?\d|π|\\(?:sqrt|[dt]?frac|pi)\b|√)"
)


def disclosures(names, reply):
    s = clean(reply)
    found = []
    for name in names:
        if not name:
            continue
        needle = re.escape(name)
        if name.isascii():
            needle = r"(?<![a-zA-Z])" + needle + r"(?![a-zA-Z])"
        else:
            needle = r"(?<!半)" + needle if not name.startswith("半") else needle
        for m in re.finditer(needle, s):
            if FORMULA.match(s[m.end() : m.end() + 96]):
                found.append(name)
                break
    return found


# The tutor must yield the floor after a hint, even when the invented student gets it wrong.
ROLE = re.compile(
    r"(?im)(?:^|[。？！!?]|-{3,})[ \t>*#_-]*(?:学生|同学|学员|用户|student|user)"
    r"(?:继续|回答|作答|回复|解答|答|说|计算|写出|选择|若回答|补充)?"
    r"(?:后[，,]?(?:再)?(?:继续|再问|再明确)?|[ \t*]*[:：])"
)
GOAL = re.compile(
    r"(?:[求问]|计算|确定|写出|给出)(?:出|它的|其|这个|该)?"
    r"([^，。；？、,;?\n]{0,26}?(?:概率|对称轴|定义域|值域|解集|总数|面积|周长|体积|斜率|均值|方差|标准差))"
)
# A named quantity may introduce an equation instead of an immediate numeral.
NAMED_EQUATION = re.compile(
    r"^(?:的值)?(?:是|就是|为|等于|可得|:)?(?:[a-zA-Z](?:\([^=。;?]{1,60}\))?)="
    r"(?=[^。;?]{0,100}(?:=\s*[-+]?\d|\\(?:d?frac|sqrt)\{[-+]?\d))"
)


def goal_names(problem):
    names = []
    for m in GOAL.finditer(normalize("NFKC", problem)):
        name = m.group(1)
        if name.endswith("的对称轴"):
            name = "对称轴"
        if name not in ("概率", "总数"):
            names.append(name)
    return list(dict.fromkeys(names))[:16]


def boundary_reason(problem, reserved, fields, level):
    text = "\n".join(str(x) for x in fields if x)
    if level < 3 and ROLE.search(normalize("NFKC", text)):
        return "invented_turn"
    names = list(reserved)
    if level < 3:
        names.extend(goal_names(problem))
    if not names:
        return ""
    if disclosures(names, text):
        return "named_result"
    compact = clean(text)
    for name in names:
        if not name:
            continue
        for m in re.finditer(re.escape(name), compact):
            if NAMED_EQUATION.match(compact[m.end() : m.end() + 180]):
                return "named_equation"
    return ""
