"""LightGBM training helpers."""

from __future__ import annotations

from typing import Any

import lightgbm as lgb


def train(
    X_train,
    y_train,
    X_val,
    y_val,
    *,
    seed: int,
    num_boost_round: int = 2000,
    early_stopping_rounds: int = 50,
    log_period: int = 100,
    params: dict[str, Any] | None = None,
) -> lgb.Booster:
    merged_params: dict[str, Any] = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "random_state": seed,
        "verbose": -1,
    }
    if params:
        merged_params.update(params)

    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

    callbacks = [lgb.early_stopping(stopping_rounds=early_stopping_rounds)]
    if log_period > 0:
        callbacks.append(lgb.log_evaluation(period=log_period))

    return lgb.train(
        merged_params,
        train_data,
        num_boost_round=num_boost_round,
        valid_sets=[train_data, val_data],
        callbacks=callbacks,
    )
