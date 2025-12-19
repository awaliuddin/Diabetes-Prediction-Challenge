"""Evaluate a trained bundle on an external labeled dataset (external validation).

This script keeps the Kaggle-trained model *frozen* (no training on external data)
and measures performance + calibration on a different labeled dataset.

Why this is useful:
- sanity-check generalization beyond the Kaggle distribution
- inspect probability quality (log-loss, Brier, ECE) with reliability plots

Important:
- Kaggle competition rules may restrict external data usage for leaderboard submissions.
  Treat this script as a learning + real-world evaluation tool unless rules explicitly allow it.
"""

from __future__ import annotations

import argparse
import json
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from src.config import load_config, resolve_path
from src.data.pipeline import prepare_features
from src.evaluation.calibration import (
    calibration_curve_data,
    calibration_metrics,
    get_bundle_calibrator,
)
from src.models.ensemble import mean_ensemble
from src.utils.logger import setup_logger


DEFAULT_EXTERNAL_DATASET = Path("data/diabetes-health-indicators-dataset/diabetes_dataset.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="External validation: score bundle on a labeled external dataset."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to config YAML (default: config/config.yaml).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_EXTERNAL_DATASET,
        help="External labeled CSV path.",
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
        help="Apply bundle calibration to ensemble probabilities (requires calibrated bundle).",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=15,
        help="Number of bins used for ECE + reliability curve diagnostics.",
    )
    parser.add_argument(
        "--keep-extra-columns",
        action="store_true",
        help=(
            "Keep non-Kaggle columns in the external CSV (they are ignored at model time anyway). "
            "Default behavior is to drop columns not used by the Kaggle pipeline."
        ),
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Write reliability diagram PNG into reports/metrics/.",
    )
    parser.add_argument(
        "--save-preds",
        action="store_true",
        help="Write per-row predictions CSV into reports/metrics/ (can be large).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("reports/metrics"),
        help="Output directory for plots/metrics/predictions (default: reports/metrics).",
    )
    parser.add_argument(
        "--nrows",
        type=int,
        default=None,
        help="Optional row limit for quick experiments.",
    )
    return parser.parse_args()


def load_latest_training_bundle(models_dir: Path) -> dict:
    candidates = sorted(models_dir.glob("bundle_[0-9]*.pkl"))
    if not candidates:
        raise FileNotFoundError(
            f"No training bundles found in {models_dir}. Run `python scripts/train.py` first."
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


def _plot_reliability(
    *,
    curve_raw: dict[str, np.ndarray],
    curve_cal: dict[str, np.ndarray] | None,
    out_path: Path,
    title: str,
) -> None:
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="perfect")
    ax.plot(curve_raw["mean_pred"], curve_raw["frac_pos"], marker="o", label="raw")
    if curve_cal is not None:
        ax.plot(curve_cal["mean_pred"], curve_cal["frac_pos"], marker="o", label="calibrated")
    ax.set_title(title)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    config = load_config(args.config) if args.config else load_config()

    dataset_path = resolve_path(args.dataset)
    id_col = config["target"]["id"]
    target_col = config["target"]["name"]

    models_dir = resolve_path(config.get("training", {}).get("models_dir", "models/final"))
    log_path = resolve_path("logs/external_validation.log")

    logger = setup_logger("external_validation", log_path)
    logger.info("Loading external dataset: %s", dataset_path)

    df = pd.read_csv(dataset_path)
    if args.nrows is not None:
        df = df.head(int(args.nrows)).copy()

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in {dataset_path}")

    if id_col not in df.columns:
        df[id_col] = np.arange(df.shape[0], dtype=int)

    if args.bundle:
        bundle = load_bundle(resolve_path(args.bundle))
    else:
        bundle = (
            load_latest_calibrated_bundle(models_dir)
            if args.calibrated
            else load_latest_training_bundle(models_dir)
        )

    logger.info("Loaded bundle: %s", bundle.get("_bundle_path"))

    fold0 = bundle["folds"][0]
    pre0 = fold0["preprocessor"]
    required_cols = set(pre0.numeric_cols_ + pre0.categorical_cols_ + [id_col, target_col])

    missing = sorted(required_cols - set(df.columns))
    if missing:
        raise ValueError(
            "External dataset is missing required Kaggle columns: "
            f"{missing}. Either map/rename columns or provide a compatible dataset."
        )

    if not args.keep_extra_columns:
        extra = sorted(set(df.columns) - required_cols)
        if extra:
            logger.info("Dropping %d non-Kaggle columns (example: %s)", len(extra), extra[:5])
        df = df[list(required_cols)].copy()

    y_true = df[target_col].to_numpy(dtype=int)

    xgb_fold_preds: list[np.ndarray] = []
    lgb_fold_preds: list[np.ndarray] = []
    cat_fold_preds: list[np.ndarray] = []

    for fold_info in bundle["folds"]:
        preprocessor = fold_info["preprocessor"]
        feature_engineer = fold_info["feature_engineer"]
        feature_cols = fold_info["feature_columns"]
        models = fold_info["models"]

        X_ext, _, _, _ = prepare_features(
            df,
            preprocessor,
            feature_engineer,
            id_col=id_col,
            target_col=target_col,
            feature_columns=feature_cols,
            fit=False,
        )

        xgb_fold_preds.append(models["xgboost"].predict(xgb.DMatrix(X_ext)))
        lgb_fold_preds.append(models["lightgbm"].predict(X_ext))
        cat_fold_preds.append(
            models["catboost"].predict(X_ext, prediction_type="Probability")[:, 1]
        )

    xgb_pred = np.mean(np.vstack(xgb_fold_preds), axis=0)
    lgb_pred = np.mean(np.vstack(lgb_fold_preds), axis=0)
    cat_pred = np.mean(np.vstack(cat_fold_preds), axis=0)
    ensemble_pred = mean_ensemble(xgb_pred, lgb_pred, cat_pred)

    def score(name: str, p: np.ndarray) -> dict[str, float]:
        out = calibration_metrics(y_true=y_true, y_pred=p, n_bins=args.bins)
        out["roc_auc"] = float(roc_auc_score(y_true, p))
        logger.info(
            "%s | roc_auc=%.6f | log_loss=%.6f | brier=%.6f | ece=%.6f",
            name,
            out["roc_auc"],
            out["log_loss"],
            out["brier"],
            out["ece"],
        )
        return out

    logger.info("External validation metrics (rows=%d, bins=%d)", df.shape[0], args.bins)
    metrics: dict[str, dict[str, float]] = {
        "xgboost": score("xgboost", xgb_pred),
        "lightgbm": score("lightgbm", lgb_pred),
        "catboost": score("catboost", cat_pred),
        "ensemble": score("ensemble", ensemble_pred),
    }

    ensemble_cal: np.ndarray | None = None
    if args.calibrated:
        calibrator = get_bundle_calibrator(bundle, target="ensemble")
        if calibrator is None:
            raise ValueError(
                "No ensemble calibrator found in bundle. Run `python scripts/calibrate.py` first, "
                "or omit --calibrated."
            )
        ensemble_cal = calibrator.predict(ensemble_pred)
        metrics["ensemble_calibrated"] = score(
            f"ensemble_calibrated({calibrator.method})", ensemble_cal
        )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = resolve_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save metrics JSON (small, always useful)
    metrics_path = out_dir / f"external_validation_{timestamp}.json"
    payload = {
        "dataset": str(dataset_path),
        "bundle": bundle.get("_bundle_path"),
        "rows": int(df.shape[0]),
        "bins": int(args.bins),
        "calibrated": bool(args.calibrated),
        "metrics": metrics,
    }
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Wrote metrics: %s", metrics_path)

    if args.plot:
        curve_raw = calibration_curve_data(y_true=y_true, y_pred=ensemble_pred, n_bins=args.bins)
        curve_cal = (
            calibration_curve_data(y_true=y_true, y_pred=ensemble_cal, n_bins=args.bins)
            if ensemble_cal is not None
            else None
        )
        plot_path = out_dir / f"external_reliability_ensemble_{timestamp}.png"
        _plot_reliability(
            curve_raw=curve_raw,
            curve_cal=curve_cal,
            out_path=plot_path,
            title="External reliability: ensemble",
        )
        logger.info("Wrote plot: %s", plot_path)

    if args.save_preds:
        preds_path = out_dir / f"external_predictions_{timestamp}.csv"
        out_df = pd.DataFrame(
            {
                id_col: df[id_col].to_numpy(),
                target_col: y_true,
                "p_xgboost": xgb_pred,
                "p_lightgbm": lgb_pred,
                "p_catboost": cat_pred,
                "p_ensemble": ensemble_pred,
            }
        )
        if ensemble_cal is not None:
            out_df["p_ensemble_calibrated"] = ensemble_cal
        out_df.to_csv(preds_path, index=False)
        logger.info("Wrote predictions: %s", preds_path)

    logger.info("Done.")


if __name__ == "__main__":
    main()
