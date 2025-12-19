"""Generate test-set predictions from the latest training bundle."""

from __future__ import annotations

import argparse
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from src.config import load_config, resolve_path
from src.data.pipeline import prepare_features
from src.evaluation.calibration import get_bundle_calibrator
from src.models.ensemble import mean_ensemble
from src.utils.logger import setup_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict with the latest trained bundle.")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to config YAML (default: config/config.yaml).",
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        default=None,
        help=(
            "Optional explicit bundle path (default: latest training bundle, "
            "or latest calibrated bundle when --calibrated is set)."
        ),
    )
    parser.add_argument(
        "--calibrated",
        action="store_true",
        help="Apply bundle calibration to the ensemble predictions (requires calibrated bundle).",
    )
    return parser.parse_args()


def load_latest_bundle(models_dir: Path) -> dict:
    candidates = sorted(models_dir.glob("bundle_[0-9]*.pkl"))
    if not candidates:
        raise FileNotFoundError(
            f"No training bundles found in {models_dir} (expected bundle_<timestamp>.pkl)"
        )
    bundle_path = candidates[-1]
    with open(bundle_path, "rb") as f:
        bundle = pickle.load(f)
    bundle["_bundle_path"] = str(bundle_path)
    return bundle


def load_latest_calibrated_bundle(models_dir: Path) -> dict:
    candidates = sorted(models_dir.glob("bundle_calibrated_*.pkl"))
    if not candidates:
        raise FileNotFoundError(
            f"No calibrated bundles found in {models_dir}. Run `python scripts/calibrate.py` first."
        )
    bundle_path = candidates[-1]
    with open(bundle_path, "rb") as f:
        bundle = pickle.load(f)
    bundle["_bundle_path"] = str(bundle_path)
    return bundle


def load_bundle(bundle_path: Path) -> dict:
    with open(bundle_path, "rb") as f:
        bundle = pickle.load(f)
    bundle["_bundle_path"] = str(bundle_path)
    return bundle


def main() -> None:
    args = parse_args()
    config = load_config(args.config) if args.config else load_config()

    test_path = resolve_path(config["data"]["test_path"])
    id_col = config["target"]["id"]

    models_dir = resolve_path(config.get("training", {}).get("models_dir", "models/final"))
    submissions_dir = resolve_path(
        config.get("prediction", {}).get("submissions_dir", "submissions")
    )
    log_path = resolve_path(config.get("prediction", {}).get("log_path", "logs/prediction.log"))

    logger = setup_logger("prediction", log_path)
    logger.info("Loading test data: %s", test_path)

    test_df = pd.read_csv(test_path)
    test_ids = test_df[id_col].to_numpy()

    if args.bundle:
        bundle = load_bundle(resolve_path(args.bundle))
    else:
        if args.calibrated:
            bundle = load_latest_calibrated_bundle(models_dir)
        else:
            bundle = load_latest_bundle(models_dir)
    logger.info("Loaded bundle: %s", bundle.get("_bundle_path"))

    xgb_fold_preds: list[np.ndarray] = []
    lgb_fold_preds: list[np.ndarray] = []
    cat_fold_preds: list[np.ndarray] = []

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
        cat_fold_preds.append(
            models["catboost"].predict(X_test, prediction_type="Probability")[:, 1]
        )

    xgb_pred = np.mean(np.vstack(xgb_fold_preds), axis=0)
    lgb_pred = np.mean(np.vstack(lgb_fold_preds), axis=0)
    cat_pred = np.mean(np.vstack(cat_fold_preds), axis=0)
    ensemble_pred = mean_ensemble(xgb_pred, lgb_pred, cat_pred)

    if args.calibrated:
        calibrator = get_bundle_calibrator(bundle, target="ensemble")
        if calibrator is None:
            raise ValueError(
                "No ensemble calibrator found in bundle. Run `python scripts/calibrate.py` first, "
                "or omit --calibrated."
            )
        ensemble_pred = calibrator.predict(ensemble_pred)
        logger.info("Applied calibration: method=%s target=ensemble", calibrator.method)

    submissions_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    stem = "predictions_calibrated" if args.calibrated else "predictions"
    latest_pred_path = submissions_dir / f"{stem}.npy"
    stamped_pred_path = submissions_dir / f"{stem}_{timestamp}.npy"
    ids_path = submissions_dir / "test_ids.npy"

    np.save(latest_pred_path, ensemble_pred)
    np.save(stamped_pred_path, ensemble_pred)
    np.save(ids_path, test_ids)

    logger.info(
        "Predictions: shape=%s range=[%.6f, %.6f]",
        ensemble_pred.shape,
        float(np.min(ensemble_pred)),
        float(np.max(ensemble_pred)),
    )
    logger.info("Saved: %s", latest_pred_path)
    logger.info("Saved: %s", stamped_pred_path)
    logger.info("Saved: %s", ids_path)


if __name__ == "__main__":
    main()
