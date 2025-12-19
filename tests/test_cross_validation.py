import numpy as np
import pandas as pd

from src.evaluation.cross_validation import cross_validate_bundle
from src.utils.logger import setup_logger


def test_cross_validate_bundle_runs_fast_on_tiny_dataset(tmp_path):
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame(
        {
            "id": np.arange(n),
            "age": rng.integers(18, 80, size=n),
            "bmi": rng.normal(28, 4, size=n),
            "systolic_bp": rng.normal(130, 15, size=n),
            "diastolic_bp": rng.normal(80, 10, size=n),
            "gender": rng.choice(["M", "F"], size=n),
        }
    )
    # Balanced-ish target.
    df["diagnosed_diabetes"] = (rng.random(n) > 0.5).astype(int)

    logger = setup_logger("test_cv", tmp_path / "cv.log")
    bundle = cross_validate_bundle(
        df,
        id_col="id",
        target_col="diagnosed_diabetes",
        n_splits=2,
        seed=42,
        logger=logger,
        use_smote=False,
        xgb_train_kwargs={"num_boost_round": 25, "early_stopping_rounds": 5, "verbose_eval": False},
        lgb_train_kwargs={"num_boost_round": 50, "early_stopping_rounds": 10, "log_period": 0},
        cat_train_kwargs={"iterations": 50, "early_stopping_rounds": 10, "verbose": 0},
    )

    assert "oof" in bundle
    assert "preds" in bundle["oof"]
    assert len(bundle["oof"]["preds"]["ensemble"]) == n
