"""Collect all experiment runs into tables for the report appendix.

  python scripts/02_summarize.py            -> outputs/tables.md (+ per_skill.csv, errors.csv)
"""
import argparse
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="outputs/experiments")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    exp = Path(a.exp)

    runs = {}
    for f in sorted(exp.glob("*/*.csv")):
        runs[(f.parent.name, f.stem)] = pd.read_csv(f, dtype=str, keep_default_na=False)
    if not runs:
        raise SystemExit("no runs found")

    overall = pd.DataFrame([
        {"model": m, "strategy": s, "n": len(d), "accuracy": (d.correct == "True").mean(),
         "no_answer": d.error_type.isin(["no_answer", "exec_error"]).sum(),
         "typical_errors": d.error_type.str.startswith("typical:").sum()}
        for (m, s), d in runs.items()
    ]).sort_values(["model", "accuracy"], ascending=[True, False])

    per_skill = pd.DataFrame({f"{m}/{s}": d.assign(c=d.correct == "True").groupby("skill").c.mean()
                              for (m, s), d in runs.items()}).round(3)
    errors = pd.concat([d[d.correct != "True"].assign(model=m, strategy=s) for (m, s), d in runs.items()])
    err_tab = errors.groupby(["model", "strategy", "error_type"]).size().rename("count").reset_index()

    # best run per model: per-skill accuracy side by side
    best = overall.loc[overall.groupby("model").accuracy.idxmax()]
    best_cols = [f"{m}/{s}" for m, s in zip(best.model, best.strategy)]

    Path(a.out).mkdir(parents=True, exist_ok=True)
    per_skill.to_csv(Path(a.out) / "per_skill.csv")
    err_tab.to_csv(Path(a.out) / "errors.csv", index=False)
    md = ["## Validation accuracy (all runs)", overall.to_markdown(index=False, floatfmt=".3f"),
          "\n## Per-skill accuracy, best run of each model", per_skill[best_cols].to_markdown(floatfmt=".2f"),
          "\n## Most frequent error types (best runs)",
          err_tab[err_tab.apply(lambda r: f"{r.model}/{r.strategy}" in best_cols, axis=1)]
          .sort_values("count", ascending=False).head(20).to_markdown(index=False)]
    (Path(a.out) / "tables.md").write_text("\n".join(md), encoding="utf-8")
    print(overall.to_string(index=False))
    print(f"\nwrote {a.out}/tables.md, per_skill.csv, errors.csv")


if __name__ == "__main__":
    main()
