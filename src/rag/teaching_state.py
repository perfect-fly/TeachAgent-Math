"""Request-carried, per-problem memory for the opt-in guided API."""

from __future__ import annotations
import json, re
from functools import lru_cache
from typing import Literal, Annotated
from pathlib import Path
from pydantic import BaseModel, Field, ConfigDict
from .conversation import starts_problem
from .answer_boundary import update_reserved, boundary_reason, ROLE
from ..learning.tagging import Tagger

ROOT = Path(__file__).resolve().parents[2]
Step = Annotated[str, Field(min_length=1, max_length=240)]
Event = Literal["unknown", "stuck", "wrong", "correct", "solved"]


class Observation(BaseModel):
    """An observation supplied by the caller, not a proficiency inferred by the model."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    outcome: Event = "unknown"
    step: Step | None = None
    stuck_point: Step | None = None
    reset: bool = False
    allow_solution: bool = False


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=16000)


class TeachingState(BaseModel):
    model_config = ConfigDict(extra="forbid")
    guidance: Literal["adaptive", "manual"] = "manual"
    problem: str = Field(default="", max_length=16000)
    completed_steps: list[Step] = Field(default_factory=list, max_length=32)
    current_stuck_point: str = Field(default="", max_length=240)
    kps: list[str] = Field(default_factory=list, max_length=6)
    level: int = Field(default=1, ge=1, le=3)
    turn: int = Field(default=0, ge=0)
    history: list[Turn] = Field(default_factory=list, max_length=12)
    reserved: list[Step] = Field(default_factory=list, max_length=16)
    consecutive_steps: int = Field(default=0, ge=0)
    failures: int = Field(default=0, ge=0)
    outcome: Event = "unknown"
    reason: str = Field(default="", max_length=120)


@lru_cache(maxsize=1)
def catalogue():
    def rows(p):
        with (ROOT / p).open(encoding="utf-8-sig") as f:
            return [json.loads(x) for x in f if x.strip()]

    nodes = rows("data/kg/nodes.jsonl")
    known = {x["id"]: x["name"] for x in nodes if x["type"] == "kp"}
    for x in rows("data/processed/knowledge_documents.jsonl"):
        known[x["id"]] = x["text"].splitlines()[0].split("】")[-1]
    return Tagger(nodes), known


@lru_cache(maxsize=256)
def identify(problem):
    tagger, known = catalogue()
    q = dict(id="input", question=problem, solution="", choice=None, flags=[])
    ids = [x["kp_id"] for x in tagger.classify(q)["labels"]]
    for key, name in known.items():
        if len(key) == 7 and name in problem and key not in ids:
            ids.append(key)
    return tuple(ids[:4])


def needs_scaffold(problem):
    """A complete problem with multiple mathematical relations merits one worked hint."""
    stem = re.split(r"(?:[（(]A[）)]|A[.．])", problem)[0]
    return (
        len(stem.strip()) >= 16
        and len(re.findall(r"[=＝<>≤≥∩∪]|\\(?:cap|cup|leq?|geq?)\b|已知|分别为|满足", stem)) >= 2
    )


def advance(query, previous=None, obs=None, *, manual=None):
    obs = obs or Observation()
    query = query.strip()
    if not query or len(query) > 16000:
        raise ValueError("状态模式需要 1 至 16000 字符的输入")
    if manual is not None and manual not in (1, 2, 3):
        raise ValueError("非法级别")
    if not previous or obs.reset or starts_problem(query):
        state = TeachingState(problem=query)
    else:
        state = previous.model_copy(deep=True)
        if not state.problem:
            state.problem = query
    state.guidance = "manual" if manual is not None else "adaptive"
    state.reserved = update_reserved(state.reserved, query)
    state.turn += 1
    known = catalogue()[1]
    state.kps = list(
        dict.fromkeys(
            [*identify(state.problem), *(k for k in state.kps if k in known), *identify(query)]
        )
    )[:6]
    event = obs.outcome
    if event == "unknown" and (
        obs.stuck_point or re.search("卡在|没看懂|不会做|还是不懂|无法继续|算不出", query)
    ):
        event = "stuck"
    state.outcome = event
    if event != "correct" or obs.stuck_point:
        state.consecutive_steps = 0
    elif obs.step and obs.step not in state.completed_steps:
        state.consecutive_steps += 1
    if event in ("correct", "solved"):
        if obs.step and obs.step not in state.completed_steps:
            state.completed_steps = (state.completed_steps + [obs.step])[-32:]
        state.current_stuck_point = obs.stuck_point or ""
        state.failures = 0
    elif event in ("wrong", "stuck"):
        if event == "wrong" and obs.step in state.completed_steps:
            state.completed_steps.remove(obs.step)
        point = obs.stuck_point or obs.step or state.current_stuck_point or query[:240]
        state.failures = state.failures + 1 if point == state.current_stuck_point else 1
        state.current_stuck_point = point
    if manual is not None:
        state.level, state.reason = manual, "手动指定"
    elif event == "solved":
        state.level, state.reason = 1, "已完成，仅核对或反思"
    elif re.search("只(?:问我|提问|给问题)|不要提示", query):
        state.level, state.reason = 1, "学生要求自主尝试"
    elif (
        obs.allow_solution
        and not state.reserved
        and state.failures >= 2
        and (
            not needs_scaffold(state.problem)
            or state.failures >= 3
            or re.search(r"(?:请|我要|给我|直接|告诉我).{0,8}(?:完整解答|完整解法|最终答案)", query)
        )
        and event in ("stuck", "wrong")
        and not re.search(r"不要.*(?:解答|答案|结果)|只(?:核对|要提示|给提示)|自己算", query)
    ):
        state.level, state.reason = 3, "同一卡点反复受阻，且本轮允许完整解答"
    elif (
        needs_scaffold(state.problem)
        and not state.current_stuck_point
        and state.consecutive_steps < 2
        and event in ("correct", "unknown")
    ):
        state.level, state.reason = 2, "多条件题先提示一步，连续完成两个不同步骤后撤回"
    elif event == "correct" and not obs.stuck_point:
        state.level, state.reason = 1, "已有进展，收回提示"
    elif state.current_stuck_point and (
        event == "wrong" or state.failures >= 2 or state.completed_steps or state.turn > 1
    ):
        state.level, state.reason = 2, "针对当前卡点给一步提示"
    else:
        state.level, state.reason = 1, "先提一个问题定位思路"
    return state


def user_memory(s):
    names = catalogue()[1]
    data = {
        "原题": s.problem,
        "已完成步骤": s.completed_steps,
        "当前卡点": s.current_stuck_point,
        "本轮记录": s.outcome,
        "知识点": [names[k] for k in s.kps if k in names],
    }
    if s.reserved:
        data["学生要自己求的量（不得给出结果）"] = s.reserved
    return json.dumps(data, ensure_ascii=False)


def messages(s):
    history = [x.model_dump() for x in s.history]
    if s.turn > 1 and (not history or history[0]["content"] != s.problem):
        history.insert(0, dict(role="user", content=s.problem))
    return history


def remember(state, query, answer):
    state = state.model_copy(deep=True)
    state.history = (
        state.history
        + [
            Turn(role="user", content=query.strip()),
            Turn(role="assistant", content=answer.strip()[:16000]),
        ]
    )[-12:]
    return state


# Visible-output guard, intentionally conservative. No unrestricted claim of semantic correctness.
LEAK = re.compile(
    r"\\boxed|(?:最终|正确)?答案\s*(?:是|为|[:：=])|(?:应选|故选|选择|选项为|选)\s*[\$（(]*[ABCD](?![A-Za-z])|(?:完整解答|完整解法|综上可得|所以结果|故结果)|(?:[∩∪]|\\(?:cap|cup))\s*[A-Za-z]\s*=\s*(?:\\?\{|∅|\\varnothing)|(?:故|所以|得到|解得|可得)\s*[$ ]*[a-zA-Z]\s*=\s*[-+]?\d",
    re.I,
)


def enumerated(text):
    """Recognize positive/negative membership statements without counting questions."""
    out = set()
    for clause in re.split(r"[。！\n]", text):
        if "?" in clause or "？" in clause:
            continue
        for m in re.finditer(r"(?:(-?\d+)\s*(?:保留|排除)|(?:保留|排除)\s*(-?\d+))", clause):
            out.add(int(m[1] or m[2]))
    return out


def gives_all_candidates(problem, prior, text):
    if not re.search(r"\\(?:cap|cup)\b|[∩∪]|交集|并集", problem):
        return False
    stem = re.split(r"(?:[（(]A[）)]|A．)", problem)[0]
    pool = {
        int(n)
        for group in re.findall(r"\\?\{\s*(-?\d+(?:\s*,\s*-?\d+)+)\s*\\?\}", stem)
        for n in group.split(",")
    }
    new = enumerated(text)
    return bool(new and pool and pool.issubset(enumerated(prior) | new))


def guard(result, state):
    if result.get("answer", "").startswith("生成失败"):
        return result
    text = result.get("answer", "")
    if state.reserved and result.get("verification") is not None:
        result = dict(result, verification=None)
    fields = [text, result.get("next_question") or ""]
    fields.extend(s.get("text", "") for s in result.get("steps") or [] if isinstance(s, dict))
    fields.extend(c.get("snippet", "") for c in result.get("citations") or [] if isinstance(c, dict))
    reason = boundary_reason(state.problem, state.reserved, fields, state.level)
    if reason:
        q = (
            "先停在你想核对的中间步骤。你用了哪些条件，列出的式子是什么？"
            if state.reserved
            else "先由你来试这一步。你准备从哪个条件入手？"
        )
        if reason == "invented_turn":
            # Keep only a standalone opening question without a calculation or an answer key.
            prefix = ROLE.split(text, maxsplit=1)[0].strip(" \n\t\r-*")
            if (
                re.fullmatch(
                    r"(?:你能|你会|请问|能否|先想想|你准备|你打算)[\u4e00-\u9fff，、]{3,60}[?？]", prefix
                )
                and not re.search("答案|结果|等于|所以|选项|解得|为[零一二三四五六七八九十]", prefix)
                and not boundary_reason(state.problem, state.reserved, [prefix], state.level)
            ):
                q = prefix
        return dict(
            result,
            answer=q,
            next_question=q,
            steps=[],
            citations=[],
            verification=None,
            unresolved_evidence_ids=[],
            guarded=True,
            guard_reason=reason,
        )
    if state.level >= 3:
        return result
    # Never stream completed solutions split into separate numbered sentences.
    extra = re.search(
        r"第[二三四2-9]步|\\(?:boxed|fbox)\{|(?:最后|最终)(?:选|求得)|(?:交集|并集)(?:为|是|等于)\s*[$\\]*\{",
        text,
    )
    prior = "\n".join(t.content for t in state.history if t.role == "assistant")
    if (
        LEAK.search(text)
        or extra
        or gives_all_candidates(state.problem, prior, text)
        or len(result.get("steps", [])) > state.level - 1
    ):
        q = "先看你还没完成的那一步，需要用到题目中的哪个条件？"
        return dict(
            result,
            answer=q,
            next_question=q,
            steps=[],
            citations=[],
            verification=None,
            guarded=True,
            guard_reason="existing_rule",
        )
    return result
