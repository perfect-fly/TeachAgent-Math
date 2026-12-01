"""sympy 数学校验工具（非阻塞：任何失败都返回 None，不中断主流程）。

三层兜底：
1. LLM 抽取失败 -> 返回 None
2. sympy 解析失败 -> 返回 None
3. 计算超时/异常 -> 返回 None
"""
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor

from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL

logger = logging.getLogger(__name__)

EXTRACT_PROMPT = """从下面的高中数学问题中提取可用于 sympy 计算的结构化信息，只输出 JSON，不要解释：
{
  "type": "derivative | solve | integrate | simplify | evaluate | none",
  "expr": "用 Python/sympy 语法的表达式，例如 x**3 - 3*x",
  "var": "变量，例如 x",
  "point": "可选，求值点"
}
如果无法提取，输出 {"type": "none"}。"""


def _clean_expr(s: str) -> str:
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("^", "**").replace("$", "").replace("\\", "")
    s = re.sub(r"\s+", "", s)
    return s


class SympyTool:
    def __init__(self):
        from openai import OpenAI

        # 没配 key 时不初始化客户端（不阻塞主流程）
        self.client = (
            OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
            if DEEPSEEK_API_KEY
            else None
        )

    def _extract(self, question: str):
        if self.client is None:
            logger.warning("sympy skipped: DEEPSEEK_API_KEY 未配置")
            return None
        try:
            resp = self.client.chat.completions.create(
                model=DEEPSEEK_MODEL,
                messages=[{"role": "user", "content": EXTRACT_PROMPT + "\n\n问题：" + question}],
                temperature=0.0,
                timeout=15,
            )
            txt = (resp.choices[0].message.content or "").strip()
            txt = re.sub(r"^```(?:json)?|```$", "", txt, flags=re.M).strip()
            return json.loads(txt)
        except Exception as e:  # noqa: BLE001
            logger.warning("sympy extract failed (non-blocking): %s", e)
            return None

    def _compute(self, spec: dict):
        from sympy import diff, integrate, simplify, solve, symbols, sympify

        t = (spec.get("type") or "none").lower()
        if t == "none" or not spec.get("expr"):
            return None
        x = symbols(spec.get("var") or "x")
        expr = sympify(_clean_expr(spec["expr"]), locals={"x": x})
        if t == "derivative":
            return f"导数 = {diff(expr, x)}"
        if t == "solve":
            return f"解 = {solve(expr, x)}"
        if t == "integrate":
            return f"积分 = {integrate(expr, x)}"
        if t == "simplify":
            return f"化简 = {simplify(expr)}"
        if t == "evaluate":
            return f"值 = {expr}"
        return None

    def verify(self, question: str, timeout: int = 8):
        """返回 {'verified': True, 'result': ..., 'spec': ...} 或 None（永不抛异常）。"""
        try:
            spec = self._extract(question)
            if not spec:
                return None
            with ThreadPoolExecutor(max_workers=1) as ex:
                fut = ex.submit(self._compute, spec)
                res = fut.result(timeout=timeout)
            if not res:
                return None
            return {"verified": True, "result": str(res), "spec": spec}
        except Exception as e:  # noqa: BLE001
            logger.warning("sympy verify failed (non-blocking): %s", e)
            return None
