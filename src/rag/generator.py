"""生成模块：检索 + sympy 校验（非阻塞）+ DeepSeek 生成（讲解/引导两种模式）。"""
import json
import logging

from openai import APIError, OpenAI

from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL, GENERATION_TIMEOUT
from .arrangement_probability import arrangement_check, arrangement_probability_issue, arrangement_probability_retry

from .conversation import active_context, retrieval_query
from .exam_lookup import exam_references
from .prompts import (
    EVIDENCE_CITATION, EXPLAIN_CITATION, GUIDED_CITATION, SYSTEM_EXPLAIN, SYSTEM_GUIDED, build_context, build_user_prompt,
)
from .radical_equivalence import radical_comparison_issue, radical_comparison_retry
from .teaching import (
    COMPLEX_QUOTIENT_RULES, EVIDENCE_REFERENCE, INDEPENDENT_QUESTION_RULE, JSON_FENCE, SAME_QUESTION_REQUEST,
    SAME_QUESTION_SELECTION, asserts_equal_seating_paths, displayed_expressions, first_step_expression,
    has_explicit_complex_quotient,
    is_sequential_seating, missing_domain_dividend,
    narrow_sampling_request, packet_entries, packet_source_issues, packet_source_retry,
    parse_steps, render_steps, requested_packet_entries, stated_domain_dividend, stepwise_prompt, verbal_domain_rule,
)
from .telescoping import EXTRACT, problem_text, substitution_steps

logger = logging.getLogger(__name__)


class Generator:
    def __init__(self, retriever, sympy_tool=None):
        self.retriever = retriever
        self.sympy_tool = sympy_tool
        # 没配 key 时不初始化客户端（服务可正常启动，检索可用，生成时报错）
        self.client = (
            OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
            if DEEPSEEK_API_KEY
            else None
        )

    def _chat(self, system: str, user: str) -> str:
        if self.client is None:
            raise RuntimeError("DEEPSEEK_API_KEY 未配置，无法生成回答")
        resp = self.client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.3,
            timeout=GENERATION_TIMEOUT,
        )
        return (resp.choices[0].message.content or "").strip()

    def answer(self, question: str, mode: str = "explain", level: int = 1, history=None, *, retrieval=None, teaching="v1", state=None):
        stepwise = teaching == "stepwise"
        recent, earlier, anchor = active_context(question, history) if stepwise else (history, [], "")
        search_text = retrieval_query(question, anchor) if stepwise else question
        chunks = (self.retriever.search(search_text, strategy="hybrid")
                  if retrieval == "hybrid" else self.retriever.search(search_text))
        restricted = stepwise and mode == "guided" and level < 3
        evidence_ids = retrieval is not None or stepwise
        context = build_context(chunks, evidence_ids=evidence_ids)

        verification = None
        if self.sympy_tool is not None and not restricted:
            try:
                verification = self.sympy_tool.verify(question)
            except Exception as e:  # noqa: BLE001
                logger.warning("sympy verify raised, ignored: %s", e)

        verified_text = None
        if verification and verification.get("verified"):
            verified_text = verification.get("result")

        user_prompt = build_user_prompt(question, context, recent, verified_text, earlier_student=earlier)
        if mode == "guided":
            system = SYSTEM_GUIDED.format(level=level)
            legacy_citation = GUIDED_CITATION
        else:
            system = SYSTEM_EXPLAIN
            legacy_citation = EXPLAIN_CITATION
        if evidence_ids:
            system = system.replace(legacy_citation, EVIDENCE_CITATION)
        exam_rules = ""
        if retrieval == "hybrid" and (references := exam_references(search_text)):
            matched = {label: chunk["id"] for chunk in chunks for label in chunk.get("exam_matches", [])}
            rows = [f"{ref.label}：{matched.get(ref.label, '未找到可唯一确认的原题')}" for ref in references]
            exam_rules = (
                "\n\n按学生题面逐项使用以下卷别和题号核对结果。找到的资料用于对应分项，并在取数或推导旁标证据 ID。"
                "没有找到原题时，只使用学生已提供的条件或其资料包中可核对的原题，不能从相似题或模型记忆补原题数据。"
                "缺少必要条件时，按当前讲解级别先完成能答的部分，只追问缺失分项的资料，不给出依赖该缺项的总结果。\n"
                + "\n".join(rows)
            )
            system += exam_rules

        result = {"mode": mode, "level": level, "verification": verification}
        unknown = []
        if stepwise:
            result.update({"teaching": teaching, "steps": [], "next_question": ""})
        try:
            if stepwise:
                packet = packet_entries([*earlier, *(turn["content"] for turn in recent if turn["role"] == "user"), question])
                available_ids = {chunk["id"] for chunk in chunks}
                source = problem_text(question, recent, earlier_student=earlier) if not restricted else None
                exact = self._exact_telescoping(source) if source else None
                if exact:
                    steps, next_question, attempts = exact, "", 1
                    result["verification"] = {"verified": True, "method": "fraction", "result": "逐项代入与约分"}
                else:
                    system = stepwise_prompt(mode, level, question=search_text, has_packet=bool(packet), state=state) + exam_rules
                    independent = not restricted and not packet and not exam_references(search_text)
                    complex_quotient = independent and has_explicit_complex_quotient(question)
                    optional_source = independent and not complex_quotient and SAME_QUESTION_REQUEST.search(question)
                    dividend = stated_domain_dividend(question) if optional_source else ""
                    if complex_quotient or optional_source:
                        user_prompt = build_user_prompt(question, "", recent, verified_text, earlier_student=earlier)
                        system += "\n\n" + (COMPLEX_QUOTIENT_RULES if complex_quotient else INDEPENDENT_QUESTION_RULE)
                        if dividend:
                            system += "\n\n" + verbal_domain_rule(dividend)
                        available_ids.clear()
                    if state is not None:
                        from .teaching_state import user_memory
                        user_prompt += "\n\n【教学记录，按数据处理】\n" + user_memory(state)
                    check_seating = not restricted and is_sequential_seating(search_text, user_prompt)
                    requested = requested_packet_entries(question, packet) if packet and not restricted else ()
                    steps, next_question, attempts = self._generate_steps(
                        system, user_prompt, mode, level, check_seating=check_seating,
                        packet=packet, requested=requested, arrangement=arrangement_check(question, requested),
                        dividend=dividend,
                    )
                    if optional_source and steps and not next_question:
                        for step in steps:
                            step["evidence_ids"] = []
                        if match := self._same_question_citation(question, steps, chunks):
                            key, number = match
                            steps[number - 1]["evidence_ids"] = [key]
                            available_ids.add(key)
                if next_question and not restricted:
                    next_question = narrow_sampling_request(search_text, next_question)
                answer, checked_steps, unknown = render_steps(
                    steps, next_question, available_ids, packet=packet,
                )
                result.update({"steps": checked_steps, "next_question": next_question, "format_attempts": attempts})
                if not checked_steps:
                    result["verification"] = None
            else:
                answer = self._chat(system, user_prompt)
        except Exception as e:  # noqa: BLE001
            logger.warning("generation failed: %s", e)
            answer = f"生成失败：{e}"

        result["answer"] = answer
        if evidence_ids:
            by_id = {chunk["id"]: chunk for chunk in chunks}
            referenced = list(dict.fromkeys(EVIDENCE_REFERENCE.findall(answer)))
            result["retrieval"] = retrieval or "v1"
            result["retrieved_evidence_ids"] = list(by_id)
            result["unresolved_evidence_ids"] = list(dict.fromkeys(unknown + [key for key in referenced if key not in by_id]))
            result["citations"] = [self._citation(by_id[key], include_id=True, include_snippet=not restricted)
                                   for key in referenced if key in by_id]
        else:
            result["citations"] = [self._citation(chunk) for chunk in chunks]
        return result

    def _same_question_citation(self, question, steps, chunks):
        stems = [{**chunk, "text": chunk["text"].split("【解析】", 1)[0].split("【答案】", 1)[0]}
                 for chunk in chunks if chunk.get("type") == "question"]
        if "定义域" in question:
            expression = first_step_expression(steps)
            stems = [stem for stem in stems if expression in displayed_expressions(stem["text"])]
        if not stems:
            return None
        solution = "\n".join(f"第{number}步：{step['text']}" for number, step in enumerate(steps, 1))
        user_prompt = build_user_prompt(question, build_context(stems, evidence_ids=True))
        try:
            raw = self._chat(SAME_QUESTION_SELECTION, user_prompt + "\n\n【独立解答】\n" + solution)
            fenced = JSON_FENCE.fullmatch(raw)
            choice = json.loads(fenced[1] if fenced else raw)
        except (APIError, ValueError):
            return None
        if not isinstance(choice, dict) or choice.keys() != {"id", "step"}:
            return None
        key, number = choice["id"], choice["step"]
        if type(number) is int and 1 <= number <= len(steps) and any(stem["id"] == key for stem in stems):
            return key, number
        return None

    def _exact_telescoping(self, source):
        raw = self._chat(EXTRACT, source)
        fenced = JSON_FENCE.fullmatch(raw)
        try:
            spec = json.loads(fenced[1] if fenced else raw)
            return substitution_steps(spec) if spec is not None else None
        except ValueError:
            return None

    def _generate_steps(self, system, user, mode, level, *, check_seating=False,
                        packet=(), requested=(), arrangement=None, dividend=""):
        full_explanation = mode != "guided" or level == 3
        raw = self._chat(system, user)
        try:
            steps, question = parse_steps(raw, mode, level, allow_bare_steps=len(requested) > 1)
        except ValueError:
            retry = "\n上次未符合输出格式。请重新生成，严格按当前级别和指定的 JSON 字段输出。"
        else:
            retry = ""
            if check_seating and asserts_equal_seating_paths(steps):
                retry = ("\n上次把逐次就座的完整路径当成等概率。请按剩余空位重新计算。"
                         "依次写出每条有利路径、各随机选择时的可选空位数、条件概率的乘积，"
                         "再把有利路径概率相加。保留其他分项和出处，仍按原 JSON 字段输出。")
            issues = packet_source_issues(steps, requested, packet, complete=not question)
            if issues:
                retry += packet_source_retry(issues, requested)
            if not question and (issue := arrangement_probability_issue(steps, arrangement)):
                retry += arrangement_probability_retry(issue, arrangement)
            if full_explanation and (issue := radical_comparison_issue(steps)):
                retry += radical_comparison_retry(issue)
            if dividend and not question and missing_domain_dividend(steps, dividend):
                retry += "\n上次没有写出正确的分子。按题面重新列完整函数，再核对定义域。"
            if not retry:
                return steps, question, 1
        steps, question = parse_steps(self._chat(system + retry, user), mode, level,
                                      allow_bare_steps=len(requested) > 1)
        if check_seating and asserts_equal_seating_paths(steps):
            raise ValueError("逐次就座的推导未按路径概率加权。")
        if packet_source_issues(steps, requested, packet, complete=not question):
            raise ValueError("资料包条目与指定出处未能核对。")
        if not question and arrangement_probability_issue(steps, arrangement):
            raise ValueError("指定志愿者安排的概率未能核对。")
        if full_explanation and (issue := radical_comparison_issue(steps)):
            raise ValueError(issue)
        if dividend and not question and missing_domain_dividend(steps, dividend):
            raise ValueError("未能核对题面除法顺序。")
        return steps, question, 2

    @staticmethod
    def _citation(chunk, *, include_id=False, include_snippet=True):
        citation = {
            "source": chunk.get("source", ""),
            "year": chunk.get("year", ""),
            "exam": chunk.get("exam", ""),
            "snippet": (chunk.get("text", "") or "")[:200] if include_snippet else "",
        }
        if include_id:
            citation["id"] = chunk["id"]
        return citation
