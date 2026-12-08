"""Reproducible FastAPI + live model checks using ONLY generated examples."""
import argparse
from contextlib import asynccontextmanager
import json
from pathlib import Path
import random
import sys
from time import perf_counter
from urllib.parse import urlsplit
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient
from openai import OpenAI
from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL
from src.api import main as api
from src.rag.generator import Generator

CONTENT = "导数定义的是切线斜率；函数值是纵坐标。两者不能混为一谈。"
EVIDENCE = "synthetic-derivative"
STEP = ("You are testing a high-school math tutor on synthetic cases. Follow the latest question and supplied facts. "
        "Return only JSON with keys steps and next_question. Each step has text and evidence_ids. "
        "Level 2: at most one short hint, never disclose the solution; one question at the end. "
        "Complete explanation: ask one clarification with empty steps if essential information is missing; "
        "otherwise give steps and use an empty next_question. Cite synthetic-derivative only if it supports that step.")
PLAIN = ("You are testing a high-school math tutor on synthetic cases. Follow supplied facts and latest question. "
         "Level 2: give one brief hint without revealing the solution. Otherwise ask for missing information or explain.")
LONG = ("The material consists only of generated hexadecimal filler and three sentinel statements. "
        "Identify their three exact values and put them in one step of JSON, "
        'using {"steps":[{"text":"...", "evidence_ids":[]}],"next_question":""}.')

class SyntheticIndex:
    def search(self, *args, **kwargs):
        return [{"id": EVIDENCE, "text": CONTENT, "type": "knowledge", "source": "合成测试单条证据"}]

@asynccontextmanager
async def no_startup(_):
    yield

def run():
    endpoint=urlsplit(DEEPSEEK_BASE_URL)
    if endpoint.scheme != "https" or endpoint.netloc not in ("api.deepseek.com","api.deepseek.com:443") or endpoint.query or endpoint.fragment:
        raise SystemExit("The configured endpoint is not the official DeepSeek HTTPS endpoint.")
    if not DEEPSEEK_API_KEY:
        raise SystemExit("No configured credential.")
    model=OpenAI(api_key=DEEPSEEK_API_KEY,base_url=DEEPSEEK_BASE_URL,max_retries=0,timeout=85)
    g=Generator.__new__(Generator)
    g.retriever=SyntheticIndex()
    g.sympy_tool=None
    state={}
    traces=[]
    def chat(_system,user):
        if not (user.endswith(state["query"]) and user.startswith("【参考资料】")):
            raise ValueError("Payload is not an expected generated benchmark input.")
        t=perf_counter()
        response=model.chat.completions.create(
            model=DEEPSEEK_MODEL,temperature=0,max_tokens=420,
            messages=[{"role":"system","content":state["system"]},{"role":"user","content":user}])
        traces.append({"model":response.model,"prompt_tokens":response.usage.prompt_tokens if response.usage else None,
                       "total_provider_ms":round((perf_counter()-t)*1000,2)})
        return response.choices[0].message.content or ""
    g._chat=chat
    output={"protocol":"synthetic index and public benchmark instructions; no project data, secrets or historic queries in payload",
            "requests":[]}
    with patch.object(api.app.router,"lifespan_context",no_startup), patch.object(api,"generator",g), TestClient(api.app) as client:
        def request(case,q,history,level,teaching,system,markers=()):
            traces.clear()
            state.update(query=q,system=system)
            t=perf_counter()
            response=client.post("/api/chat/guided",json={"query":q,"level":level,
                "history":history,"retrieval":"v1","teaching":teaching})
            result=response.json()
            answer=result.get("answer","")
            if answer.startswith("生成失败："):
                answer="生成失败（详细错误不写入验收记录）"
            output["requests"].append({"id":case,"teaching":teaching,"level":level,"status":response.status_code,
                "available":bool(answer and not answer.startswith("生成失败")), "latency_ms":round((perf_counter()-t)*1000,2),
                "generation_calls":list(traces),"answer":answer,"next_question":result.get("next_question",""),
                "evidence_ids":[x["id"] for x in result.get("citations",[]) if x.get("id")],
                "unknown_evidence_ids":result.get("unresolved_evidence_ids",[]),
                "marker_matches":{s:s in answer for s in markers}})
        opening="已知函数 f(x)=x^2+4x，求 x=3 处切线的斜率。"
        history=[{"role":"user","content":opening}]
        for _ in range(4):
            history.extend([{"role":"assistant","content":"先写出你得到的那个量。"},{"role":"user","content":"我在检查代入，先别揭晓答案。"}])
        q="我求出了函数值，那这个数直接就是斜率吗？只提示下一步。"
        for arm,system in [("v1",PLAIN),("stepwise",STEP)]:
            request("MISCONCEPTION",q,history,2,arm,system)
        q="已知混装零件的两种来源次品率是 1/6、1/9，现任抽一件为次品，求来自第一种来源的概率。"
        for arm,system in [("v1",PLAIN),("stepwise",STEP)]:
            request("MISSING_PRIOR",q,[],3,arm,system)
        history=[{"role":"user","content":q},{"role":"assistant","content":"需要知道两种来源的件数比。"}]
        for arm,system in [("v1",PLAIN),("stepwise",STEP)]:
            request("PRIOR_PROVIDED","两种来源件数比为 2:3，请给完整解答。",history,3,arm,system)
        rng=random.Random(4673)
        filler=[" ".join(f"{rng.getrandbits(28):07x}" for _ in range(60)) for _ in range(180)]
        codes=("ORBIT-714","HARBOR-285","MINT-936")
        for pos,tag,code in zip((0,90,179),("ALPHA","BETA","GAMMA"),codes):
            filler[pos] = f"{tag}: {code}. "+filler[pos]
        q="Synthetic lookup exercise. Return the three sentinel values ALPHA, BETA, GAMMA.\n"+"\n".join(filler)
        request("LONG_SENTINELS",q,[],3,"stepwise",LONG,codes)
    return output

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    result=run()
    serialized=json.dumps(result,ensure_ascii=False,indent=2)
    if args.output:
        out=args.output.resolve()
        base=Path(__file__).resolve().parents[1]/"data"/"eval"/"v2_final"
        if not out.is_relative_to(base): raise SystemExit("Use data/eval/v2_final for this output.")
        out.parent.mkdir(exist_ok=True)
        with out.open("x",encoding="utf-8") as f:
            f.write(serialized+"\n")
    print(serialized)
