"""校验 SFT 数据格式：messages 结构、角色交替、长度分布。"""
import json
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
SFT = BASE / "data" / "sft"


def check_file(path):
    if not path.exists():
        print(f"[{path.name}] 不存在，跳过")
        return
    rows = [json.loads(l) for l in path.open(encoding="utf-8")]
    n = len(rows)
    bad = 0
    lens = []
    roles_ok = 0
    for r in rows:
        msgs = r.get("messages") or []
        if not msgs or msgs[0].get("role") != "system":
            bad += 1
            continue
        if not all(m.get("role") in ("system", "user", "assistant") and (m.get("content") or "").strip() for m in msgs):
            bad += 1
            continue
        # 角色需 user 开头（system 后）
        body = [m["role"] for m in msgs[1:]]
        if body and body[0] == "user":
            roles_ok += 1
        lens.append(sum(len(m["content"]) for m in msgs))
    print(f"[{path.name}] 条数={n}, 格式错误={bad}, user开头={roles_ok}, "
          f"字符长度 平均={sum(lens)/len(lens):.0f} 最大={max(lens)}" if lens else f"[{path.name}] 条数={n}, 格式错误={bad}")


def main():
    print("=== SFT 数据校验 ===")
    for name in ["format_train.jsonl", "format_val.jsonl", "capability_train.jsonl", "capability_val.jsonl"]:
        check_file(SFT / name)
    # 统计 level / confusion 分布
    for name in ["format_train.jsonl", "capability_train.jsonl"]:
        p = SFT / name
        if not p.exists():
            continue
        rows = [json.loads(l) for l in p.open(encoding="utf-8")]
        levels = Counter(r.get("meta", {}).get("level") for r in rows if r.get("meta", {}).get("level"))
        conf = Counter(r.get("meta", {}).get("confusion_type") for r in rows if r.get("meta", {}).get("confusion_type"))
        if levels:
            print(f"  {name} level 分布: {dict(levels)}")
        if conf:
            print(f"  {name} 困惑类型分布: {dict(conf)}")


if __name__ == "__main__":
    main()
