"""CatBoost training helpers."""

from __future__ import annotations

from typing import Any

from catboost import CatBoostClassifier


def train(
    X_train,
    y_train,
    X_val,
    y_val,
    *,
    seed: int,
    iterations: int = 2000,
    early_stopping_rounds: int = 50,
    verbose: int = 100,
    params: dict[str, Any] | None = None,
) -> CatBoostClassifier:
    merged_params: dict[str, Any] = {
        "iterations": iterations,
        "learning_rate": 0.05,
        "depth": 6,
        "eval_metric": "AUC",
        "random_seed": seed,
        "logging_level": "Silent",
    }
    if params:
        merged_params.update(params)

    model = CatBoostClassifier(**merged_params)
    model.fit(
        X_train,
        y_train,
        eval_set=(X_val, y_val),
        early_stopping_rounds=early_stopping_rounds,
        verbose=verbose,
    )
    return model
