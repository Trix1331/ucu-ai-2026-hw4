"""Compare prompting strategies for one model on the fixed validation split.

Example (Kaggle, T4):
  python scripts/01_prompting_experiments.py --model mamay --strategies direct,cot,cot_fs,plan_solve,pot,pot_fs --sc 5
  python scripts/01_prompting_experiments.py --model gemma --strategies direct,cot,cot_fs,plan_solve,pot,pot_fs --sc 5
  python scripts/01_prompting_experiments.py --model outputs/merged/mamay-pot-sft --tag mamay-sft --strategies pot --sc 5
Outputs: outputs/experiments/<tag>/<strategy>.csv (scored rows), raw generations (.jsonl) and
one line per run in outputs/experiments/summary.csv.
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hw4.data import get_split, load_train  # noqa: E402
from hw4.evaluate import error_table, per_skill, score, summary  # noqa: E402
from hw4.llm import check_not_garbled, make_backend  # noqa: E402
from hw4.pipeline import combine, run_strategy  # noqa: E402
from hw4.prompts import STRATEGIES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--strategies", default="direct,cot,cot_fs,plan_solve,pot,pot_fs")
    ap.add_argument("--sc", type=int, default=0, help="self-consistency samples for cot_fs/pot/pot_fs (0 = off)")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--k_shot", type=int, default=3)
    ap.add_argument("--backend", default="vllm", choices=["vllm", "hf", "mock"])
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--tp", type=int, default=0, help="0 = all visible GPUs")
    ap.add_argument("--data", default=None)
    ap.add_argument("--split_file", default="outputs/split.csv")
    ap.add_argument("--out", default="outputs/experiments")
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N val rows")
    a = ap.parse_args()

    tag = a.tag or Path(a.model).name
    out_dir = Path(a.out) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    _, val = get_split(load_train(a.data), a.split_file)
    if a.limit:
        val = val.head(a.limit)
    print(f"model={a.model} tag={tag} val rows={len(val)}")

    kw = {} if a.backend == "mock" else dict(dtype=a.dtype, tp=a.tp)
    backend = make_backend(a.model, a.backend, **kw)
    if a.backend != "mock":
        check_not_garbled(backend)

    runs, results = [], {}
    for strat in a.strategies.split(","):
        assert strat in STRATEGIES, strat
        runs.append((strat, 1, 0.0))
        if a.sc > 1 and strat in ("cot_fs", "pot", "pot_fs", "cot"):
            runs.append((strat, a.sc, a.temperature))

    summ_rows = []
    for strat, n, temp in runs:
        name = strat if n == 1 else f"{strat}_sc{n}"
        t0 = time.time()
        pred = run_strategy(backend, val, strat, n=n, temperature=temp, k_shot=a.k_shot,
                            raw_path=out_dir / f"{name}.jsonl")
        results[name] = pred
        summ_rows.append(_report(tag, name, pred, val, out_dir, time.time() - t0))

    # hybrid: pool program and chain-of-thought votes (program samples win ties)
    for p, c in ((f"pot_fs_sc{a.sc}", f"cot_fs_sc{a.sc}"), ("pot_fs", "cot_fs")):
        if p in results and c in results:
            summ_rows.append(_report(tag, f"hybrid[{p}+{c}]", combine([results[p], results[c]]), val, out_dir, 0))
            break

    summ = pd.DataFrame(summ_rows)
    path = Path(a.out) / "summary.csv"
    summ.to_csv(path, mode="a", header=not path.exists(), index=False)
    print(summ.to_string(index=False))
    backend.close()


def _report(tag, name, pred, val, out_dir, secs):
    sc = score(pred, val)
    sc.drop(columns=["typical_errors"]).to_csv(out_dir / f"{name}.csv", index=False)
    s = {"model": tag, "strategy": name, **summary(sc), "minutes": round(secs / 60, 1)}
    print(f"\n== {tag} / {name}: acc={s['accuracy']:.3f}  ({s['minutes']} min)")
    worst = per_skill(sc).sort_values().head(5)
    print("   weakest skills:", ", ".join(f"{k}={v:.2f}" for k, v in worst.items()))
    print(error_table(sc, top=5).to_string(index=False))
    return s


if __name__ == "__main__":
    main()
