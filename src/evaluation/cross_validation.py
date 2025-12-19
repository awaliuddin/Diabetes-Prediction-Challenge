"""Cross-validation utilities used by the training script."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import xgboost as xgb

from src.data.feature_engineer import FeatureEngineer
from src.data.pipeline import prepare_features
from src.data.preprocessor import DataPreprocessor
from src.models import catboost_model, lightgbm_model, xgboost_model
from src.models.ensemble import mean_ensemble


def cross_validate_bundle(
    df: pd.DataFrame,
    *,
    id_col: str,
    target_col: str,
    n_splits: int,
    seed: int,
    logger: logging.Logger,
    use_smote: bool = True,
    xgb_train_kwargs: dict[str, Any] | None = None,
    lgb_train_kwargs: dict[str, Any] | None = None,
    cat_train_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    y_all = df[target_col].astype(int)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    oof_xgb = np.zeros(len(df), dtype=float)
    oof_lgb = np.zeros(len(df), dtype=float)
    oof_cat = np.zeros(len(df), dtype=float)

    folds: list[dict[str, Any]] = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(df, y_all), start=1):
        logger.info("\n%s", "=" * 60)
        logger.info("Fold %d/%d", fold, n_splits)
        logger.info("%s", "=" * 60)

        df_train = df.iloc[train_idx].reset_index(drop=True)
        df_val = df.iloc[val_idx].reset_index(drop=True)

        preprocessor = DataPreprocessor(id_col=id_col, target_col=target_col)
        feature_engineer = FeatureEngineer()

        X_train, y_train, _, feature_cols = prepare_features(
            df_train,
            preprocessor,
            feature_engineer,
            id_col=id_col,
            target_col=target_col,
            fit=True,
        )
        X_val, y_val, _, _ = prepare_features(
            df_val,
            preprocessor,
            feature_engineer,
            id_col=id_col,
            target_col=target_col,
            feature_columns=feature_cols,
            fit=False,
        )

        if use_smote:
            smote = SMOTE(random_state=seed)
            X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
        else:
            X_train_res, y_train_res = X_train, y_train

        logger.info("Training XGBoost...")
        xgb_model = xgboost_model.train(
            X_train_res, y_train_res, X_val, y_val, seed=seed, **(xgb_train_kwargs or {})
        )
        xgb_pred = xgb_model.predict(xgb.DMatrix(X_val))
        xgb_score = roc_auc_score(y_val, xgb_pred)

        logger.info("Training LightGBM...")
        lgb_model = lightgbm_model.train(
            X_train_res, y_train_res, X_val, y_val, seed=seed, **(lgb_train_kwargs or {})
        )
        lgb_pred = lgb_model.predict(X_val)
        lgb_score = roc_auc_score(y_val, lgb_pred)

        logger.info("Training CatBoost...")
        cat_model = catboost_model.train(
            X_train_res, y_train_res, X_val, y_val, seed=seed, **(cat_train_kwargs or {})
        )
        cat_pred = cat_model.predict(X_val, prediction_type="Probability")[:, 1]
        cat_score = roc_auc_score(y_val, cat_pred)

        oof_xgb[val_idx] = xgb_pred
        oof_lgb[val_idx] = lgb_pred
        oof_cat[val_idx] = cat_pred

        logger.info(
            "Fold %d scores: XGB %.6f  LGB %.6f  CAT %.6f", fold, xgb_score, lgb_score, cat_score
        )

        folds.append(
            {
                "fold": fold,
                "preprocessor": preprocessor,
                "feature_engineer": feature_engineer,
                "feature_columns": feature_cols,
                "models": {"xgboost": xgb_model, "lightgbm": lgb_model, "catboost": cat_model},
                "scores": {"xgboost": xgb_score, "lightgbm": lgb_score, "catboost": cat_score},
                "n_train": int(len(train_idx)),
                "n_val": int(len(val_idx)),
            }
        )

    oof_ensemble = mean_ensemble(oof_xgb, oof_lgb, oof_cat)

    return {
        "meta": {"n_splits": n_splits, "seed": seed, "id_col": id_col, "target_col": target_col},
        "folds": folds,
        "oof": {
            "y_true": y_all.to_numpy(dtype=float),
            "preds": {
                "xgboost": oof_xgb,
                "lightgbm": oof_lgb,
                "catboost": oof_cat,
                "ensemble": oof_ensemble,
            },
        },
    }
