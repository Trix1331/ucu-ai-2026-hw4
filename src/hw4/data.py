"""Data loading and the fixed validation split used for every comparison."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

KAGGLE_DIR = "/kaggle/input/ukrainian-school-math-slm-hw4-ucu-ai-2026"
SPLIT_SEED = 2026
VAL_FRACTION = 0.30


def data_dir(path: str | None = None) -> Path:
    for p in (path, os.environ.get("HW4_DATA"), KAGGLE_DIR, "data"):
        if p and Path(p, "train.csv").exists():
            return Path(p)
    raise FileNotFoundError("train.csv not found: pass --data or set HW4_DATA")


def load_train(path: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(data_dir(path) / "train.csv", dtype=str, keep_default_na=False)
    for col in ("steps", "hints", "typical_errors"):
        df[col] = df[col].apply(lambda s: json.loads(s) if s else [])
    return df


def load_test(path: str | None = None) -> pd.DataFrame:
    return pd.read_csv(data_dir(path) / "test.csv", dtype=str, keep_default_na=False)


def load_sample_submission(path: str | None = None) -> pd.DataFrame:
    return pd.read_csv(data_dir(path) / "sample_submission.csv", dtype=str, keep_default_na=False)


def make_split(train: pd.DataFrame, frac: float = VAL_FRACTION, seed: int = SPLIT_SEED) -> pd.Series:
    """Stratified by skill: returns a Series 'train'/'val' aligned with train.index."""
    split = pd.Series("train", index=train.index)
    for _, g in train.groupby("skill"):
        n_val = max(1, round(len(g) * frac))
        split.loc[g.sample(n=n_val, random_state=seed).index] = "val"
    return split


def get_split(train: pd.DataFrame, split_file: str | Path = "outputs/split.csv") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the saved split (or create and save it) and return (train_part, val_part)."""
    split_file = Path(split_file)
    if split_file.exists():
        s = pd.read_csv(split_file, dtype=str).set_index("id")["split"]
    else:
        s = make_split(train)
        s.index = train["id"].values
        split_file.parent.mkdir(parents=True, exist_ok=True)
        s.rename("split").rename_axis("id").reset_index().to_csv(split_file, index=False)
    lab = train["id"].map(s)
    assert lab.notna().all(), "split file does not cover train.csv"
    return train[lab == "train"].reset_index(drop=True), train[lab == "val"].reset_index(drop=True)
