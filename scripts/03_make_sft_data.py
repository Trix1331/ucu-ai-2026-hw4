"""Build the SFT dataset: problems (train part of the split + our synthetic ones) solved by a
teacher model as Python programs; only programs whose executed answer equals the known answer are kept.

  # distillation from Qwen3-4B (allowed as a teacher, never used for test answers)
  python scripts/03_make_sft_data.py --teacher qwen3 --per_skill 150 --n 4
  # self-distillation / rejection sampling from MamayLM itself
  python scripts/03_make_sft_data.py --teacher mamay --out outputs/sft/pot_self.jsonl

Validation rows are never used, and synthetic problems identical to a validation or test
statement are dropped. Output: jsonl with chat `messages` + `source` (train/synthetic) + `skill`.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hw4.answers import format_value, value_from_program  # noqa: E402
from hw4.data import get_split, load_test, load_train  # noqa: E402
from hw4.llm import make_backend  # noqa: E402
from hw4.prompts import MAX_TOKENS, build_conversation  # noqa: E402
from hw4.sandbox import extract_code, run_programs  # noqa: E402
from hw4.synth import generate  # noqa: E402


def clean_code(code: str) -> str:
    lines = [ln.rstrip() for ln in code.strip().splitlines()]
    return "\n".join(ln for ln in lines if ln.strip() not in ("", "print(answer)"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="qwen3")
    ap.add_argument("--per_skill", type=int, default=150, help="synthetic problems per skill (0 = none)")
    ap.add_argument("--n", type=int, default=4, help="teacher samples per problem")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--keep", type=int, default=1, help="distinct correct programs kept per problem")
    ap.add_argument("--max_lines", type=int, default=25)
    ap.add_argument("--backend", default="vllm")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--data", default=None)
    ap.add_argument("--split_file", default="outputs/split.csv")
    ap.add_argument("--out", default="outputs/sft/pot_sft.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    train = load_train(a.data)
    tr, val = get_split(train, a.split_file)
    pool = tr.assign(source="train")[["id", "skill", "skill_title", "statement", "answer", "source"]]
    if a.per_skill:
        exclude = set(val.statement) | set(load_test(a.data).statement) | set(tr.statement)
        pool = pd.concat([pool, pd.DataFrame(generate(a.per_skill, a.seed, exclude))], ignore_index=True)
    print("problems:", pool.source.value_counts().to_dict())

    kw = {} if a.backend == "mock" else dict(dtype=a.dtype)
    teacher = make_backend(a.teacher, a.backend, **kw)
    rows = pool.to_dict("records")
    convs = [build_conversation(r, "pot_fs") for r in rows]
    resp = teacher.generate(convs, n=a.n, temperature=a.temperature, max_tokens=MAX_TOKENS["pot_fs"], seed=a.seed)
    teacher.close()

    codes = [extract_code(x) for rs in resp for x in rs]
    results = run_programs(codes)
    out, stats = [], Counter()
    it = iter(zip(codes, results))
    for r, rs in zip(rows, resp):
        kept = []
        for _ in rs:
            code, res = next(it)
            if not res["ok"] or not code:
                continue
            pred = format_value(value_from_program(res["type"], res["value"]), r["statement"])
            code = clean_code(code)
            if pred == r["answer"] and code not in kept and len(code.splitlines()) <= a.max_lines:
                kept.append(code)
        kept = kept[: a.keep]
        stats[(r["source"], r["skill"], bool(kept))] += 1
        for code in kept:
            msgs = build_conversation(r, "pot") + [{"role": "assistant", "content": f"```python\n{code}\n```"}]
            out.append({"id": r["id"], "skill": r["skill"], "source": r["source"], "messages": msgs})

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")

    # teacher yield per source/skill (= teacher pass@n): useful for the report
    df = pd.DataFrame([{"source": s, "skill": k, "solved": v, "count": c} for (s, k, v), c in stats.items()])
    y = df.pivot_table(index=["source", "skill"], columns="solved", values="count", fill_value=0)
    y["yield"] = (y.get(True, 0) / y.sum(axis=1)).round(3)
    y.to_csv(Path(a.out).with_suffix(".yield.csv"))
    print(y.groupby(level=0)["yield"].mean().round(3).to_string())
    print("lowest-yield skills:\n", y["yield"].sort_values().head(6).to_string())
    print(f"wrote {len(out)} examples -> {a.out}")


if __name__ == "__main__":
    main()
