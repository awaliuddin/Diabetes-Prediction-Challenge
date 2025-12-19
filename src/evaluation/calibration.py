"""Probability calibration utilities.

Calibration answers: "When the model says 0.7, does ~70% of those cases actually
have diabetes?"

Note: Kaggle S5E12 is scored with ROC-AUC, which is *ranking-based*. Any strictly
monotonic calibration (Platt scaling, isotonic regression) typically does not
change ROC-AUC much. Calibration is still valuable for:
- trustworthy probabilities (threshold selection, risk communication)
- improving log-loss/Brier score (if you track them)
- making ensemble outputs interpretable
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss


CalibrationMethod = Literal["platt", "isotonic"]


def _clip_proba(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    return np.clip(p, eps, 1.0 - eps)


def _logit(p: np.ndarray) -> np.ndarray:
    p = _clip_proba(p)
    return np.log(p / (1.0 - p))


@dataclass
class CalibrationModel:
    method: CalibrationMethod
    model: Any

    def predict(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=float)

        if self.method == "isotonic":
            out = self.model.predict(_clip_proba(p))
            return np.clip(out, 0.0, 1.0)

        if self.method == "platt":
            x = _logit(p).reshape(-1, 1)
            return self.model.predict_proba(x)[:, 1]

        raise ValueError(f"Unknown calibration method: {self.method}")


def fit_calibrator(
    *, y_true: np.ndarray, y_pred: np.ndarray, method: CalibrationMethod
) -> CalibrationModel:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=float)

    if method == "isotonic":
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(_clip_proba(y_pred), y_true)
        return CalibrationModel(method="isotonic", model=iso)

    if method == "platt":
        lr = LogisticRegression(solver="lbfgs", max_iter=1000)
        lr.fit(_logit(y_pred).reshape(-1, 1), y_true)
        return CalibrationModel(method="platt", model=lr)

    raise ValueError(f"Unknown calibration method: {method}")


def expected_calibration_error(
    *, y_true: np.ndarray, y_pred: np.ndarray, n_bins: int = 15
) -> float:
    """Compute ECE with uniform bins in [0, 1]."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_pred = np.clip(y_pred, 0.0, 1.0)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_pred, bin_edges[1:-1], right=True)

    ece = 0.0
    n = float(len(y_pred))
    for b in range(n_bins):
        mask = bin_ids == b
        if not np.any(mask):
            continue
        acc = float(np.mean(y_true[mask]))
        conf = float(np.mean(y_pred[mask]))
        ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


def calibration_metrics(
    *, y_true: np.ndarray, y_pred: np.ndarray, n_bins: int = 15
) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=float)
    y_pred = np.clip(y_pred, 0.0, 1.0)

    return {
        "log_loss": float(log_loss(y_true, _clip_proba(y_pred))),
        "brier": float(brier_score_loss(y_true, y_pred)),
        "ece": expected_calibration_error(y_true=y_true, y_pred=y_pred, n_bins=n_bins),
    }


def calibration_curve_data(
    *, y_true: np.ndarray, y_pred: np.ndarray, n_bins: int = 15
) -> dict[str, np.ndarray]:
    """Return points for a reliability diagram (fraction positives vs mean predicted value)."""
    frac_pos, mean_pred = calibration_curve(
        np.asarray(y_true, dtype=int),
        np.asarray(y_pred, dtype=float),
        n_bins=n_bins,
        strategy="uniform",
    )
    return {"mean_pred": mean_pred, "frac_pos": frac_pos}


def add_calibration_to_bundle(
    bundle: dict[str, Any],
    *,
    method: CalibrationMethod,
    targets: list[str],
    n_bins: int = 15,
    created_at: str,
) -> dict[str, Any]:
    """Fit calibrators on OOF preds and attach them to a bundle.

    Expects:
    - bundle["oof"]["y_true"]
    - bundle["oof"]["preds"][target]
    """
    y_true = np.asarray(bundle["oof"]["y_true"], dtype=int)
    preds: dict[str, Any] = bundle["oof"]["preds"]

    target_map: dict[str, Any] = {}
    for target in targets:
        if target not in preds:
            raise KeyError(f"Target '{target}' not found in bundle['oof']['preds']")
        y_pred = np.asarray(preds[target], dtype=float)
        before = calibration_metrics(y_true=y_true, y_pred=y_pred, n_bins=n_bins)
        calibrator = fit_calibrator(y_true=y_true, y_pred=y_pred, method=method)
        y_cal = calibrator.predict(y_pred)
        after = calibration_metrics(y_true=y_true, y_pred=y_cal, n_bins=n_bins)

        target_map[target] = {
            "calibrator": calibrator,
            "metrics_before": before,
            "metrics_after": after,
            "curve_before": calibration_curve_data(y_true=y_true, y_pred=y_pred, n_bins=n_bins),
            "curve_after": calibration_curve_data(y_true=y_true, y_pred=y_cal, n_bins=n_bins),
        }

    bundle["calibration"] = {
        "method": method,
        "n_bins": int(n_bins),
        "created_at": created_at,
        "targets": target_map,
    }
    return bundle


def get_bundle_calibrator(bundle: dict[str, Any], *, target: str) -> CalibrationModel | None:
    calib = bundle.get("calibration", {})
    targets = calib.get("targets", {})
    entry = targets.get(target)
    if not entry:
        return None
    return entry.get("calibrator")
