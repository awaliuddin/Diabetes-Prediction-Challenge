"""Ensembling utilities."""

from __future__ import annotations

import numpy as np


def mean_ensemble(*preds: np.ndarray) -> np.ndarray:
    stacked = np.vstack([np.asarray(p, dtype=float) for p in preds])
    return np.mean(stacked, axis=0)
