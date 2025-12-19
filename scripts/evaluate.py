"""Report out-of-fold ROC-AUC scores from the latest training bundle."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from src.config import load_config, resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate latest bundle OOF metrics.")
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
        help="Optional explicit bundle path (default: latest training bundle in models dir).",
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


def load_bundle(bundle_path: Path) -> dict:
    with open(bundle_path, "rb") as f:
        bundle = pickle.load(f)
    bundle["_bundle_path"] = str(bundle_path)
    return bundle


def main() -> None:
    args = parse_args()
    config = load_config(args.config) if args.config else load_config()

    models_dir = resolve_path(config.get("training", {}).get("models_dir", "models/final"))

    if args.bundle:
        bundle = load_bundle(resolve_path(args.bundle))
    else:
        bundle = load_latest_bundle(models_dir)

    y_true = np.asarray(bundle["oof"]["y_true"], dtype=float)
    oof_preds = bundle["oof"]["preds"]

    print(f"Bundle: {bundle.get('_bundle_path')}")
    print(f"Folds: {bundle['meta']['n_splits']}  Seed: {bundle['meta']['seed']}")

    for name in ("xgboost", "lightgbm", "catboost", "ensemble"):
        if name not in oof_preds:
            continue
        score = roc_auc_score(y_true, np.asarray(oof_preds[name], dtype=float))
        print(f"{name:9s} OOF ROC-AUC: {score:.6f}")


if __name__ == "__main__":
    main()
