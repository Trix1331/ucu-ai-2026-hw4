"""Accuracy per skill and error analysis against the `typical_errors` of train.csv."""
from __future__ import annotations

import pandas as pd

from .answers import is_correct


def score(pred: pd.DataFrame, gold: pd.DataFrame) -> pd.DataFrame:
    """Merge predictions with gold rows and label every row (correct / error category)."""
    m = gold[["id", "skill", "statement", "answer", "typical_errors"]].merge(pred[["id", "pred"] + [
        c for c in ("agreement", "first_error") if c in pred]], on="id", how="left")
    m["correct"] = [is_correct(p, a) for p, a in zip(m.pred, m.answer)]
    m["error_type"] = [error_type(r) for r in m.to_dict("records")]
    return m


def error_type(r: dict) -> str:
    if r["correct"]:
        return "correct"
    if r["pred"] is None or (isinstance(r["pred"], float) and pd.isna(r["pred"])):
        return "no_answer" if not r.get("first_error") else "exec_error"
    for te in r.get("typical_errors") or []:
        if str(te.get("value")) == str(r["pred"]):
            return "typical:" + te.get("id", "?")
    return "other"


def summary(scored: pd.DataFrame) -> dict:
    return {"n": len(scored), "accuracy": round(scored.correct.mean(), 4),
            "no_answer": int(scored.error_type.isin(["no_answer", "exec_error"]).sum()),
            "typical_err": int(scored.error_type.str.startswith("typical:").sum())}


def per_skill(scored: pd.DataFrame) -> pd.Series:
    return scored.groupby("skill").correct.mean().round(3)


def error_table(scored: pd.DataFrame, top: int = 15) -> pd.DataFrame:
    wrong = scored[~scored.correct]
    return (wrong.groupby(["skill", "error_type"]).size().rename("count")
            .reset_index().sort_values("count", ascending=False).head(top))


def show_errors(scored: pd.DataFrame, k: int = 2) -> None:
    """Print at most k wrong examples per skill (keeps notebooks short)."""
    wrong = scored[~scored.correct]
    for skill, g in wrong.groupby("skill"):
        for r in g.head(k).itertuples():
            print(f"[{skill}] {r.statement[:90]} | gold={r.answer} pred={r.pred} ({r.error_type})")
