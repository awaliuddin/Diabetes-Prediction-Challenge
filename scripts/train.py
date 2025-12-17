"""Training Pipeline for Kaggle Diabetes Prediction Challenge (Playground Series S5E12).

Key properties:
- Leakage-free preprocessing/feature engineering: fit is done inside each CV fold.
- Inference-safe: each fold stores its own fitted transformers + feature columns.
- Persisted artifacts: a single pickle "bundle" is saved under models/final/.
"""

from __future__ import annotations

import logging
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]

import numpy as np
import pandas as pd
import yaml
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import lightgbm as lgb
import xgboost as xgb

from src.data.feature_engineer import FeatureEngineer
from src.data.pipeline import prepare_features
from src.data.preprocessor import DataPreprocessor
from src.utils.logger import setup_logger
from src.utils.reproducibility import set_seed


CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"
DEFAULT_SEED = 42


def load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(path: str | Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return PROJECT_ROOT / p


def train_xgboost(X_train, y_train, X_val, y_val, seed: int) -> xgb.Booster:
    params = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": seed,
        "tree_method": "hist",
    }

    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)

    return xgb.train(
        params,
        dtrain,
        num_boost_round=2000,
        evals=[(dtrain, "train"), (dval, "val")],
        early_stopping_rounds=50,
        verbose_eval=100,
    )


def train_lightgbm(X_train, y_train, X_val, y_val, seed: int) -> lgb.Booster:
    params = {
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

    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

    return lgb.train(
        params,
        train_data,
        num_boost_round=2000,
        valid_sets=[train_data, val_data],
        callbacks=[lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(period=100)],
    )


def train_catboost(X_train, y_train, X_val, y_val, seed: int) -> CatBoostClassifier:
    model = CatBoostClassifier(
        iterations=2000,
        learning_rate=0.05,
        depth=6,
        eval_metric="AUC",
        random_seed=seed,
        logging_level="Silent",
    )

    model.fit(
        X_train,
        y_train,
        eval_set=(X_val, y_val),
        early_stopping_rounds=50,
        verbose=100,
    )

    return model


def cross_validate_bundle(
    df: pd.DataFrame,
    *,
    id_col: str,
    target_col: str,
    n_splits: int,
    seed: int,
    logger: logging.Logger,
) -> Dict[str, Any]:
    y_all = df[target_col].astype(int)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    oof_xgb = np.zeros(len(df), dtype=float)
    oof_lgb = np.zeros(len(df), dtype=float)
    oof_cat = np.zeros(len(df), dtype=float)

    folds: List[Dict[str, Any]] = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(df, y_all), start=1):
        logger.info("\n%s", "=" * 60)
        logger.info("Fold %d/%d", fold, n_splits)
        logger.info("%s", "=" * 60)

        df_train = df.iloc[train_idx].reset_index(drop=True)
        df_val = df.iloc[val_idx].reset_index(drop=True)

        preprocessor = DataPreprocessor()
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

        smote = SMOTE(random_state=seed)
        X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

        logger.info("Training XGBoost...")
        xgb_model = train_xgboost(X_train_res, y_train_res, X_val, y_val, seed)
        xgb_pred = xgb_model.predict(xgb.DMatrix(X_val))
        xgb_score = roc_auc_score(y_val, xgb_pred)

        logger.info("Training LightGBM...")
        lgb_model = train_lightgbm(X_train_res, y_train_res, X_val, y_val, seed)
        lgb_pred = lgb_model.predict(X_val)
        lgb_score = roc_auc_score(y_val, lgb_pred)

        logger.info("Training CatBoost...")
        cat_model = train_catboost(X_train_res, y_train_res, X_val, y_val, seed)
        cat_pred = cat_model.predict(X_val, prediction_type="Probability")[:, 1]
        cat_score = roc_auc_score(y_val, cat_pred)

        # Assign back into OOF arrays using the original indices
        oof_xgb[val_idx] = xgb_pred
        oof_lgb[val_idx] = lgb_pred
        oof_cat[val_idx] = cat_pred

        logger.info("Fold %d scores: XGB %.6f  LGB %.6f  CAT %.6f", fold, xgb_score, lgb_score, cat_score)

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

    oof_ensemble = (oof_xgb + oof_lgb + oof_cat) / 3.0

    bundle = {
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

    return bundle


def main() -> None:
    config = load_config()

    seed = int(config.get("training", {}).get("random_seed", DEFAULT_SEED))
    n_splits = int(config.get("training", {}).get("n_splits", 5))

    train_path = resolve_path(config["data"]["train_path"])
    id_col = config["target"]["id"]
    target_col = config["target"]["name"]

    models_dir = resolve_path(config.get("training", {}).get("models_dir", "models/final"))
    artifacts_dir = resolve_path(config.get("training", {}).get("artifacts_dir", "models/artifacts"))

    log_path = resolve_path(config.get("training", {}).get("log_path", "logs/training.log"))
    logger = setup_logger("training", log_path)

    set_seed(seed)

    logger.info("Loading training data: %s", train_path)
    train_df = pd.read_csv(train_path)

    if target_col not in train_df.columns:
        raise ValueError(f"Target column '{target_col}' not found in {train_path}")

    logger.info("Rows: %d  Cols: %d", train_df.shape[0], train_df.shape[1])
    logger.info("Target distribution:\n%s", train_df[target_col].value_counts(normalize=True))

    logger.info("Starting %d-fold CV...", n_splits)
    bundle = cross_validate_bundle(
        train_df,
        id_col=id_col,
        target_col=target_col,
        n_splits=n_splits,
        seed=seed,
        logger=logger,
    )

    y_true = bundle["oof"]["y_true"]
    preds = bundle["oof"]["preds"]

    logger.info("\n%s", "=" * 60)
    logger.info("FINAL CROSS-VALIDATION RESULTS")
    logger.info("%s", "=" * 60)
    for name in ("xgboost", "lightgbm", "catboost", "ensemble"):
        score = roc_auc_score(y_true, preds[name])
        logger.info("%s OOF ROC-AUC: %.6f", name.upper(), score)

    models_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    bundle_path = models_dir / f"bundle_{timestamp}.pkl"

    with open(bundle_path, "wb") as f:
        pickle.dump(bundle, f)

    # Also persist a small JSON-like summary for quick review.
    summary = {
        "bundle": str(bundle_path),
        "meta": bundle["meta"],
        "oof_auc": {name: float(roc_auc_score(y_true, preds[name])) for name in preds},
    }
    with open(artifacts_dir / f"summary_{timestamp}.pkl", "wb") as f:
        pickle.dump(summary, f)

    logger.info("Saved bundle: %s", bundle_path)
    logger.info("Training completed.")


if __name__ == "__main__":
    main()
