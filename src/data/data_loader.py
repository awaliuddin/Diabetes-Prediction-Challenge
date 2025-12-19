"""Data loading utilities for the Kaggle Playground Series S5E12 dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import resolve_path


def load_csv(path: str | Path, *, nrows: int | None = None) -> pd.DataFrame:
    resolved = resolve_path(path)
    return pd.read_csv(resolved, nrows=nrows)


def load_train_df(train_path: str | Path, *, nrows: int | None = None) -> pd.DataFrame:
    return load_csv(train_path, nrows=nrows)


def load_test_df(test_path: str | Path, *, nrows: int | None = None) -> pd.DataFrame:
    return load_csv(test_path, nrows=nrows)
