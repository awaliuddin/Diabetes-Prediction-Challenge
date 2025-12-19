import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split

from src.models import catboost_model, lightgbm_model, xgboost_model


def _make_synthetic_binary_data(n: int = 300, seed: int = 7) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "f_age": rng.normal(0, 1, size=n),
            "f_bmi": rng.normal(0, 1, size=n),
            "f_bp": rng.normal(0, 1, size=n),
            "f_lipids": rng.normal(0, 1, size=n),
        }
    )
    logits = 0.8 * X["f_age"] - 0.6 * X["f_bmi"] + 0.3 * X["f_bp"] + 0.2 * X["f_lipids"]
    probs = 1 / (1 + np.exp(-logits))
    y = (rng.random(n) < probs).astype(int)
    return X, y


def test_xgboost_train_and_predict_runs():
    X, y = _make_synthetic_binary_data()
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = xgboost_model.train(
        X_train,
        y_train,
        X_val,
        y_val,
        seed=42,
        num_boost_round=50,
        early_stopping_rounds=10,
        verbose_eval=False,
    )
    preds = model.predict(xgb.DMatrix(X_val))
    assert preds.shape == (len(X_val),)


def test_lightgbm_train_and_predict_runs():
    X, y = _make_synthetic_binary_data()
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = lightgbm_model.train(
        X_train,
        y_train,
        X_val,
        y_val,
        seed=42,
        num_boost_round=100,
        early_stopping_rounds=20,
        log_period=0,
    )
    preds = model.predict(X_val)
    assert preds.shape == (len(X_val),)


def test_catboost_train_and_predict_runs():
    X, y = _make_synthetic_binary_data()
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = catboost_model.train(
        X_train,
        y_train,
        X_val,
        y_val,
        seed=42,
        iterations=100,
        early_stopping_rounds=20,
        verbose=0,
    )
    preds = model.predict(X_val, prediction_type="Probability")[:, 1]
    assert preds.shape == (len(X_val),)
