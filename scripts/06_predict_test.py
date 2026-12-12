"""Predict test.csv and write a valid submission.

  python scripts/06_predict_test.py --model outputs/merged/mamay-pot-syn --strategy pot --sc 8 \
      --fallback cot_fs --out submissions/mamay_sft_pot_sc8.csv

Every answer comes from the model: its program is executed (tool use) or its final number is
parsed; this script only formats the value. Rows where the program samples disagree
(agreement < --low_agree) or fail get extra chain-of-thought samples, and all samples are pooled.
"""
import argparse
import re
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hw4.data import load_sample_submission, load_test  # noqa: E402
from hw4.llm import check_not_garbled, make_backend, resolve  # noqa: E402
from hw4.pipeline import combine, run_strategy  # noqa: E402

CANON = re.compile(r"-?\d+|-?\d+\.\d*[1-9]|-?\d+/\d+")


def check_allowed(model: str) -> None:
    """Submissions must come from Gemma-3-4B or MamayLM-4B (base or our fine-tune)."""
    name = resolve(model)
    text = name
    for fn in ("config.json", "adapter_config.json"):
        f = Path(name, fn)
        if not f.exists() and not Path(name).exists():  # Hub repo id: read its config
            try:
                from huggingface_hub import hf_hub_download

                f = Path(hf_hub_download(name, fn))
            except Exception:
                continue
        if f.exists():
            text += " " + f.read_text(encoding="utf-8")[:6000]
    if "qwen" in text.lower() or not re.search(r"gemma-?3|mamaylm", text, re.I):
        raise SystemExit(f"{model} is not Gemma-3-4B / MamayLM-4B: not allowed for test predictions")


def run_chunked(backend, df, strategy, tag, ckpt_dir, chunk, **kw):
    """run_strategy in chunks; every finished chunk is saved, so a crash/timeout can be resumed
    (re-run the same command: finished chunks are loaded from disk)."""
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    for i in range(0, len(df), chunk):
        f = ckpt_dir / f"{tag}_{i // chunk:03d}.csv"
        if f.exists():
            part = pd.read_csv(f, dtype={"id": str, "pred": str})
            print(f"[{tag}] chunk {i // chunk}: loaded {len(part)} rows from checkpoint", flush=True)
        else:
            t0 = time.time()
            part = run_strategy(backend, df.iloc[i:i + chunk].reset_index(drop=True), strategy, **kw)
            part.to_csv(f, index=False)
            print(f"[{tag}] chunk {i // chunk}: {len(part)} rows in {(time.time() - t0) / 60:.1f} min", flush=True)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def write_submission(res, sample, out):
    pred = res.set_index("id").pred.reindex(sample.id)
    print(f"no answer for {int(pred.isna().sum())} rows -> '0'")
    sub = pd.DataFrame({"id": sample.id.values, "answer": pred.fillna("0").astype(str).values})
    assert len(sub) == len(sample) and sub.id.is_unique
    bad = ~sub.answer.str.fullmatch(CANON.pattern)
    assert not bad.any(), sub[bad].head()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out, index=False)
    return sub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--strategy", default="pot")
    ap.add_argument("--sc", type=int, default=1, help="samples per problem (1 = greedy)")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--fallback", default="cot_fs", help="'' to disable")
    ap.add_argument("--fallback_n", type=int, default=5)
    ap.add_argument("--low_agree", type=float, default=0.6)
    ap.add_argument("--backend", default="vllm")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--tp", type=int, default=0, help="0 = all visible GPUs")
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default="submissions/submission.csv")
    ap.add_argument("--chunk", type=int, default=400, help="rows per checkpointed chunk")
    ap.add_argument("--ckpt", default=None, help="checkpoint dir (default: outputs/ckpt/<out name>)")
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N test rows (output is NOT a valid submission)")
    a = ap.parse_args()

    if a.backend != "mock":
        check_allowed(a.model)
    test = load_test(a.data)
    kw = {} if a.backend == "mock" else dict(dtype=a.dtype, tp=a.tp)
    backend = make_backend(a.model, a.backend, **kw)
    if a.backend != "mock":
        check_not_garbled(backend)

    temp = a.temperature if a.sc > 1 else 0.0
    sample = load_sample_submission(a.data)
    ckpt = a.ckpt or f"outputs/ckpt/{Path(a.out).stem}"
    if a.limit:
        test = test.head(a.limit)
        sample = sample[sample.id.isin(test.id)].reset_index(drop=True)
    res = run_chunked(backend, test, a.strategy, a.strategy, ckpt, a.chunk, n=a.sc, temperature=temp)
    write_submission(res, sample, a.out)  # preliminary file: valid already, improved below
    print(f"preliminary submission written to {a.out}", flush=True)
    if a.fallback:
        unsure = res.pred.isna() | (res.agreement < a.low_agree)
        print(f"fallback {a.fallback} x{a.fallback_n} on {int(unsure.sum())} low-agreement rows")
        if unsure.any():
            sub = test[unsure.values].reset_index(drop=True)
            fb = run_chunked(backend, sub, a.fallback, f"fb_{a.fallback}", ckpt, a.chunk, n=a.fallback_n,
                             temperature=a.temperature if a.fallback_n > 1 else 0.0)
            merged = combine([res[unsure.values].reset_index(drop=True), fb])
            res = pd.concat([res[~unsure.values], merged]).set_index("id").loc[test.id].reset_index()
    backend.close()

    sub = write_submission(res, sample, a.out)
    res.to_csv(Path(a.out).with_suffix(".details.csv"), index=False)
    print(f"wrote {a.out}; mean agreement {res.agreement.mean():.3f}")


if __name__ == "__main__":
    main()
