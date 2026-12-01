"""把 messages 格式转成 ShareGPT 格式（LLaMA-Factory 标准）。"""
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
SFT = BASE / "data" / "sft"

ROLE_MAP = {"system": "system", "user": "human", "assistant": "gpt"}


def main():
    for name in ["format_train.jsonl", "format_val.jsonl", "capability_train.jsonl", "capability_val.jsonl"]:
        p = SFT / name
        if not p.exists():
            continue
        rows = [json.loads(l) for l in p.open(encoding="utf-8")]
        out = SFT / name.replace(".jsonl", "_sharegpt.jsonl")
        with out.open("w", encoding="utf-8") as f:
            for r in rows:
                conv = [{"from": ROLE_MAP.get(m["role"], "human"), "value": m["content"]} for m in r["messages"]]
                f.write(json.dumps({"conversations": conv, "meta": r.get("meta", {})}, ensure_ascii=False) + "\n")
        print(f"{out.name}: {len(rows)} 条")


if __name__ == "__main__":
    main()
