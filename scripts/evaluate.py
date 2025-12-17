"""Model evaluation utilities.

Loads the latest trained bundle and reports overall OOF ROC-AUC per model.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]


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
    models_dir = PROJECT_ROOT / "models" / "final"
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
