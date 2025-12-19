import numpy as np

from src.evaluation.calibration import (
    add_calibration_to_bundle,
    expected_calibration_error,
    fit_calibrator,
)


def test_expected_calibration_error_is_zero_for_perfect_calibration():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0.0, 0.0, 1.0, 1.0])
    ece = expected_calibration_error(y_true=y_true, y_pred=y_pred, n_bins=5)
    assert ece == 0.0


def test_fit_calibrator_outputs_probabilities_in_range():
    y_true = np.array([0, 0, 1, 1, 1, 0])
    y_pred = np.array([0.2, 0.1, 0.8, 0.9, 0.7, 0.3])

    for method in ("platt", "isotonic"):
        cal = fit_calibrator(y_true=y_true, y_pred=y_pred, method=method)
        out = cal.predict(y_pred)
        assert out.shape == y_pred.shape
        assert np.all(out >= 0.0) and np.all(out <= 1.0)


def test_add_calibration_to_bundle_attaches_metadata_and_models():
    y_true = np.array([0, 0, 1, 1, 1, 0])
    y_pred = np.array([0.2, 0.1, 0.8, 0.9, 0.7, 0.3])
    bundle = {"oof": {"y_true": y_true, "preds": {"ensemble": y_pred}}}

    add_calibration_to_bundle(
        bundle,
        method="isotonic",
        targets=["ensemble"],
        n_bins=5,
        created_at="test",
    )

    assert bundle["calibration"]["method"] == "isotonic"
    assert bundle["calibration"]["created_at"] == "test"
    entry = bundle["calibration"]["targets"]["ensemble"]
    assert entry["calibrator"].method == "isotonic"
    assert "metrics_before" in entry and "metrics_after" in entry
