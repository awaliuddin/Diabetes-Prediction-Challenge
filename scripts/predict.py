"""Prediction pipeline.

Loads the latest training bundle (models + per-fold fitted transformers) and
creates ensemble predictions for the Kaggle test set.
"""

from __future__ import annotations

import pickle
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import xgboost as xgb

PROJECT_ROOT = Path(__file__).resolve().parents[1]

from src.data.pipeline import prepare_features
from src.utils.logger import setup_logger


CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def resolve_path(path: str | Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return PROJECT_ROOT / p


def load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_latest_bundle(models_dir: Path) -> dict:
    candidates = sorted(models_dir.glob("bundle_*.pkl"))
    if not candidates:
        raise FileNotFoundError(f"No bundle_*.pkl found in {models_dir}")
    bundle_path = candidates[-1]
    with open(bundle_path, "rb") as f:
        bundle = pickle.load(f)
    bundle["_bundle_path"] = str(bundle_path)
    return bundle


def main() -> None:
    config = load_config()

    test_path = resolve_path(config["data"]["test_path"])
    id_col = config["target"]["id"]

    models_dir = resolve_path(config.get("training", {}).get("models_dir", "models/final"))
    submissions_dir = resolve_path(config.get("prediction", {}).get("submissions_dir", "submissions"))
    log_path = resolve_path(config.get("prediction", {}).get("log_path", "logs/prediction.log"))

    logger = setup_logger("prediction", log_path)

    logger.info("Loading test data: %s", test_path)
    test_df = pd.read_csv(test_path)
    test_ids = test_df[id_col].to_numpy()

    bundle = load_latest_bundle(models_dir)
    logger.info("Loaded bundle: %s", bundle.get("_bundle_path"))

    # Collect predictions across folds
    xgb_fold_preds = []
    lgb_fold_preds = []
    cat_fold_preds = []

    for fold_info in bundle["folds"]:
        preprocessor = fold_info["preprocessor"]
        feature_engineer = fold_info["feature_engineer"]
        feature_cols = fold_info["feature_columns"]
        models = fold_info["models"]

        X_test, _, _, _ = prepare_features(
            test_df,
            preprocessor,
            feature_engineer,
            id_col=id_col,
            target_col=None,
            feature_columns=feature_cols,
            fit=False,
        )

        xgb_fold_preds.append(models["xgboost"].predict(xgb.DMatrix(X_test)))
        lgb_fold_preds.append(models["lightgbm"].predict(X_test))
        cat_fold_preds.append(models["catboost"].predict(X_test, prediction_type="Probability")[:, 1])

    xgb_pred = np.mean(np.vstack(xgb_fold_preds), axis=0)
    lgb_pred = np.mean(np.vstack(lgb_fold_preds), axis=0)
    cat_pred = np.mean(np.vstack(cat_fold_preds), axis=0)

    ensemble_pred = (xgb_pred + lgb_pred + cat_pred) / 3.0

    submissions_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    latest_path = submissions_dir / "predictions.npy"
    stamped_path = submissions_dir / f"predictions_{timestamp}.npy"

    np.save(latest_path, ensemble_pred)
    np.save(stamped_path, ensemble_pred)

    # Save IDs alongside for easier debugging/repro.
    np.save(submissions_dir / "test_ids.npy", test_ids)

    logger.info("Predictions: shape=%s range=[%.6f, %.6f]", ensemble_pred.shape, float(ensemble_pred.min()), float(ensemble_pred.max()))
    logger.info("Saved: %s", latest_path)
    logger.info("Saved: %s", stamped_path)


if __name__ == "__main__":
    main()
