"""Train models for the Kaggle Diabetes Prediction Challenge (Playground Series S5E12).

This script produces a single reusable pickle "bundle" containing:
- per-fold fitted preprocessors + feature engineering state
- per-fold trained models (XGBoost, LightGBM, CatBoost)
- out-of-fold predictions + scores
"""

from __future__ import annotations

import argparse
import pickle
from datetime import datetime
from pathlib import Path

from sklearn.metrics import roc_auc_score

from src.config import load_config, resolve_path
from src.data.data_loader import load_train_df
from src.evaluation.cross_validation import cross_validate_bundle
from src.utils.logger import setup_logger
from src.utils.reproducibility import set_seed


DEFAULT_SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CV ensemble and write bundle artifacts.")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to config YAML (default: config/config.yaml).",
    )
    parser.add_argument(
        "--nrows",
        type=int,
        default=None,
        help="Optional row limit for quick experiments/tests.",
    )
    parser.add_argument(
        "--no-smote",
        action="store_true",
        help="Disable SMOTE (useful for debugging or very small datasets).",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use smaller model budgets for quicker iteration (not for best score).",
    )
    parser.add_argument(
        "--n-splits", type=int, default=None, help="Override training.n_splits from config."
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Override training.random_seed from config."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config) if args.config else load_config()

    seed = int(
        args.seed
        if args.seed is not None
        else config.get("training", {}).get("random_seed", DEFAULT_SEED)
    )
    n_splits = int(
        args.n_splits
        if args.n_splits is not None
        else config.get("training", {}).get("n_splits", 5)
    )

    train_path = resolve_path(config["data"]["train_path"])
    id_col = config["target"]["id"]
    target_col = config["target"]["name"]

    models_dir = resolve_path(config.get("training", {}).get("models_dir", "models/final"))
    artifacts_dir = resolve_path(
        config.get("training", {}).get("artifacts_dir", "models/artifacts")
    )
    log_path = resolve_path(config.get("training", {}).get("log_path", "logs/training.log"))

    logger = setup_logger("training", log_path)
    set_seed(seed)

    logger.info("Loading training data: %s", train_path)
    train_df = load_train_df(train_path, nrows=args.nrows)

    if target_col not in train_df.columns:
        raise ValueError(f"Target column '{target_col}' not found in {train_path}")

    logger.info("Rows: %d  Cols: %d", train_df.shape[0], train_df.shape[1])
    logger.info("Target distribution:\n%s", train_df[target_col].value_counts(normalize=True))

    logger.info("Starting %d-fold CV...", n_splits)
    xgb_train_kwargs = None
    lgb_train_kwargs = None
    cat_train_kwargs = None
    if args.fast:
        xgb_train_kwargs = {"num_boost_round": 300, "early_stopping_rounds": 30, "verbose_eval": 50}
        lgb_train_kwargs = {"num_boost_round": 500, "early_stopping_rounds": 50, "log_period": 50}
        cat_train_kwargs = {"iterations": 500, "early_stopping_rounds": 50, "verbose": 50}

    bundle = cross_validate_bundle(
        train_df,
        id_col=id_col,
        target_col=target_col,
        n_splits=n_splits,
        seed=seed,
        logger=logger,
        use_smote=not args.no_smote,
        xgb_train_kwargs=xgb_train_kwargs,
        lgb_train_kwargs=lgb_train_kwargs,
        cat_train_kwargs=cat_train_kwargs,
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
    summary_path = artifacts_dir / f"summary_{timestamp}.pkl"

    with open(bundle_path, "wb") as f:
        pickle.dump(bundle, f)

    summary = {
        "bundle": str(bundle_path),
        "meta": bundle["meta"],
        "oof_auc": {name: float(roc_auc_score(y_true, preds[name])) for name in preds},
    }
    with open(summary_path, "wb") as f:
        pickle.dump(summary, f)

    logger.info("Saved bundle: %s", bundle_path)
    logger.info("Saved summary: %s", summary_path)
    logger.info("Training completed.")


if __name__ == "__main__":
    main()
