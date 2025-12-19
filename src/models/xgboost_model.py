"""XGBoost training helpers."""

from __future__ import annotations

from typing import Any

import xgboost as xgb


def train(
    X_train,
    y_train,
    X_val,
    y_val,
    *,
    seed: int,
    num_boost_round: int = 2000,
    early_stopping_rounds: int = 50,
    verbose_eval: int = 100,
    params: dict[str, Any] | None = None,
) -> xgb.Booster:
    merged_params: dict[str, Any] = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": seed,
        "tree_method": "hist",
    }
    if params:
        merged_params.update(params)

    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)

    return xgb.train(
        merged_params,
        dtrain,
        num_boost_round=num_boost_round,
        evals=[(dtrain, "train"), (dval, "val")],
        early_stopping_rounds=early_stopping_rounds,
        verbose_eval=verbose_eval,
    )
