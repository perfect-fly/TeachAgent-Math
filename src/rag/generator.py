"""生成模块：检索 + sympy 校验（非阻塞）+ DeepSeek 生成（讲解/引导两种模式）。"""
import logging

from openai import OpenAI

from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL

from .prompts import SYSTEM_EXPLAIN, SYSTEM_GUIDED, build_context, build_user_prompt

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
            timeout=120,
        )
        return (resp.choices[0].message.content or "").strip()

    def answer(self, question: str, mode: str = "explain", level: int = 1, history=None):
        chunks = self.retriever.search(question)
        context = build_context(chunks)

        verification = None
        if self.sympy_tool is not None:
            try:
                verification = self.sympy_tool.verify(question)
            except Exception as e:  # noqa: BLE001
                logger.warning("sympy verify raised, ignored: %s", e)

        verified_text = None
        if verification and verification.get("verified"):
            verified_text = verification.get("result")

        user_prompt = build_user_prompt(question, context, history, verified_text)
        if mode == "guided":
            system = SYSTEM_GUIDED.format(level=level)
        else:
            system = SYSTEM_EXPLAIN

        try:
            answer = self._chat(system, user_prompt)
        except Exception as e:  # noqa: BLE001
            logger.warning("generation failed: %s", e)
            answer = f"生成失败：{e}"

        citations = [
            {
                "source": c.get("source", ""),
                "year": c.get("year", ""),
                "exam": c.get("exam", ""),
                "snippet": (c.get("text", "") or "")[:200],
            }
            for c in chunks
        ]
        return {
            "answer": answer,
            "citations": citations,
            "mode": mode,
            "level": level,
            "verification": verification,
        }
