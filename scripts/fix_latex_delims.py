"""统一 LaTeX 定界符：\(...\) -> $...$，\[...\] -> $$...$$。"""
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
SFT = BASE / "data" / "sft"


def fix(s: str) -> str:
    s = s.replace("\\[", "$$").replace("\\]", "$$")
    s = s.replace("\\(", "$").replace("\\)", "$")
    return s


def main():
    for name in ["format_train.jsonl", "format_val.jsonl", "capability_train.jsonl", "capability_val.jsonl"]:
        p = SFT / name
        if not p.exists():
            print(f"{name}: 不存在，跳过")
            continue
        rows = [json.loads(l) for l in p.open(encoding="utf-8")]
        changed = 0
        for r in rows:
            for m in r.get("messages", []):
                old = m.get("content", "")
                new = fix(old)
                if new != old:
                    changed += 1
                    m["content"] = new
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}: {len(rows)} 条, 修正 {changed} 条消息")


if __name__ == "__main__":
    main()
