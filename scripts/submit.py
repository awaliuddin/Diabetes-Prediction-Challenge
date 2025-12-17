"""Create Kaggle submission file from latest predictions."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def resolve_path(path: str | Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return PROJECT_ROOT / p


def load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_latest_predictions(submissions_dir: Path) -> tuple[np.ndarray, Path]:
    stamped = sorted(submissions_dir.glob("predictions_*.npy"))
    if stamped:
        path = stamped[-1]
        return np.load(path), path

    path = submissions_dir / "predictions.npy"
    if not path.exists():
        raise FileNotFoundError(f"No predictions found in {submissions_dir}")
    return np.load(path), path


def main() -> Path:
    config = load_config()

    test_path = resolve_path(config["data"]["test_path"])
    id_col = config["target"]["id"]
    target_col = config["target"]["name"]
    submissions_dir = resolve_path(config.get("prediction", {}).get("submissions_dir", "submissions"))

    test_df = pd.read_csv(test_path)
    test_ids = test_df[id_col]

    submissions_dir.mkdir(parents=True, exist_ok=True)
    predictions, pred_path = load_latest_predictions(submissions_dir)

    submission = pd.DataFrame({id_col: test_ids, target_col: predictions})

    if submission.shape[0] != len(test_ids):
        raise ValueError("Mismatch in number of predictions")
    if not ((submission[target_col] >= 0).all() and (submission[target_col] <= 1).all()):
        raise ValueError("Predictions must be probabilities in [0, 1]")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = submissions_dir / f"submission_{timestamp}.csv"
    submission.to_csv(output_path, index=False)

    print(f"Loaded predictions: {pred_path}")
    print(f"Wrote submission: {output_path}")
    print(submission.head())

    return output_path


if __name__ == "__main__":
    main()
