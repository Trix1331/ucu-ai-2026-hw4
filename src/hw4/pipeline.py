"""Run a prompting strategy on a set of problems: generate -> parse/execute -> format -> vote."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from .answers import format_value, parse_cot_answer, value_from_program
from .prompts import KIND, MAX_TOKENS, build_conversation
from .sandbox import extract_code, run_programs


def answers_from_responses(responses: list[list[str]], statements: list[str], kind: str) -> tuple[list[list], list[list]]:
    """For every problem: list of formatted answers (None if invalid) and error notes, one per sample."""
    flat = [(i, r) for i, rs in enumerate(responses) for r in rs]
    preds = [[] for _ in responses]
    errs = [[] for _ in responses]
    if kind == "code":
        results = run_programs([extract_code(r) for _, r in flat])
        for (i, _), res in zip(flat, results):
            val = value_from_program(res["type"], res["value"]) if res["ok"] else None
            preds[i].append(format_value(val, statements[i]))
            errs[i].append(None if res["ok"] else res["error"])
    else:
        for i, r in flat:
            p = format_value(parse_cot_answer(r), statements[i])
            preds[i].append(p)
            errs[i].append(None if p is not None else "no number")
    return preds, errs


def vote(samples: list) -> tuple[str | None, float]:
    """Majority vote over valid answers; ties go to the earliest sample. Returns (answer, agreement)."""
    valid = [s for s in samples if s is not None]
    if not valid:
        return None, 0.0
    ans, cnt = Counter(valid).most_common(1)[0]
    return ans, cnt / len(samples)


def run_strategy(backend, df: pd.DataFrame, strategy: str, n: int = 1, temperature: float = 0.0,
                 k_shot: int = 3, seed: int = 0, raw_path: str | Path | None = None) -> pd.DataFrame:
    rows = df.to_dict("records")
    convs = [build_conversation(r, strategy, k_shot) for r in rows]
    responses = backend.generate(convs, n=n, temperature=temperature, max_tokens=MAX_TOKENS[strategy], seed=seed)
    preds, errs = answers_from_responses(responses, [r["statement"] for r in rows], KIND[strategy])
    out = []
    for r, ps, es in zip(rows, preds, errs):
        ans, agree = vote(ps)
        out.append({"id": r["id"], "skill": r["skill"], "pred": ans, "agreement": round(agree, 3),
                    "samples": json.dumps(ps, ensure_ascii=False),
                    "first_error": next((e for e in es if e), None)})
    res = pd.DataFrame(out)
    if raw_path:
        Path(raw_path).parent.mkdir(parents=True, exist_ok=True)
        with open(raw_path, "w", encoding="utf-8") as f:
            for r, rs in zip(rows, responses):
                f.write(json.dumps({"id": r["id"], "responses": rs}, ensure_ascii=False) + "\n")
    return res


def combine(results: list[pd.DataFrame]) -> pd.DataFrame:
    """Pool the samples of several strategies (e.g. PoT + CoT) and vote again; the first
    result's samples come first, so it wins ties."""
    base = results[0][["id", "skill"]].copy()
    pooled = [sum((json.loads(r.loc[i, "samples"]) for r in results), []) for i in range(len(base))]
    votes = [vote(p) for p in pooled]
    base["pred"] = [v[0] for v in votes]
    base["agreement"] = [round(v[1], 3) for v in votes]
    base["samples"] = [json.dumps(p, ensure_ascii=False) for p in pooled]
    base["first_error"] = None
    return base
