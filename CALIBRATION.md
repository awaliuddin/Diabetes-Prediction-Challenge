# Probability Calibration (How-To)

Calibration answers a simple question:

> When the model says “70% risk”, do ~70% of those people actually have diabetes?

For Kaggle S5E12 the metric is **ROC-AUC**, which is mostly about **ranking**.
Calibration is still useful because this repo is also meant to produce **meaningful probabilities**
(for thresholds, risk communication, and real-world decision support).

## What this repo calibrates

This repo saves a training **bundle** that includes out-of-fold (OOF) predictions:
- `bundle["oof"]["y_true"]`
- `bundle["oof"]["preds"]["ensemble"]` (and optionally per-model preds)

We fit a calibration model on OOF predictions (not training predictions), which avoids leakage.

## Quick start (recommended)

1) Train a bundle (OOF predictions are created automatically):

```bash
python scripts/train.py
```

2) Fit a calibrator on the OOF ensemble predictions and write a calibrated bundle:

```bash
python scripts/calibrate.py --method isotonic --targets ensemble --plot
```

This prints calibration metrics **before → after** (lower is better):
- `log_loss`: punishes confident wrong predictions heavily
- `brier`: mean squared error of probabilities vs labels
- `ece`: expected calibration error (average gap between predicted prob and observed rate)

Note: these “after” metrics are computed on the same OOF set used to fit the calibrator.
OOF avoids model-training leakage, but the calibrator itself can still overfit (especially isotonic),
so treat these numbers as diagnostics rather than a strict generalization estimate.

And writes a reliability diagram PNG into `reports/metrics/`.

3) Generate calibrated test predictions:

```bash
python scripts/predict.py --calibrated
```

This writes:
- `submissions/predictions_calibrated.npy`
- `submissions/predictions_calibrated_<timestamp>.npy`

By default, `--calibrated` loads the latest `models/final/bundle_calibrated_*.pkl`.
If you want to pin a specific file:

```bash
python scripts/predict.py --bundle models/final/bundle_calibrated_<timestamp>.pkl --calibrated
```

4) Build a Kaggle submission from the latest predictions:

```bash
python scripts/submit.py
```

## Choosing a calibration method

### Isotonic regression (`--method isotonic`)
- Learns a flexible monotonic mapping.
- Works best with lots of data (we have it).
- Can overfit on smaller datasets.

### Platt scaling (`--method platt`)
- Fits a 1D logistic regression on the model’s log-odds.
- More stable on smaller datasets.
- Less flexible than isotonic.

## Advanced usage

Calibrate multiple targets (the `bundle["oof"]["preds"]` keys):

```bash
python scripts/calibrate.py --method isotonic --targets ensemble,xgboost,lightgbm,catboost --plot
```

Choose bin count (controls the reliability curve + ECE diagnostics):

```bash
python scripts/calibrate.py --bins 20
```

Calibrate a specific bundle + write to an explicit output path:

```bash
python scripts/calibrate.py \
  --bundle models/final/bundle_20251217_150652.pkl \
  --out models/final/bundle_calibrated_baseline.pkl
```

## “Does calibration help Kaggle ROC-AUC?”

Usually: **not much**.

ROC-AUC depends on the ordering of predictions; monotonic calibration typically preserves ordering.
Calibration is still valuable in this repo because we care about probabilities you can trust, not just a leaderboard rank.

## Threshold selection (after calibration)

Once probabilities are calibrated, you can choose an operating threshold depending on what matters:
- higher recall (fewer missed diabetics) vs
- higher precision (fewer false alarms)

Use OOF predictions to pick a threshold (so you don’t overfit):

```python
import numpy as np
from sklearn.metrics import precision_recall_curve

y_true = np.asarray(bundle["oof"]["y_true"], dtype=int)

# Use calibrated probabilities (not the raw OOF preds)
cal = bundle["calibration"]["targets"]["ensemble"]["calibrator"]
p = cal.predict(np.asarray(bundle["oof"]["preds"]["ensemble"], dtype=float))

prec, rec, thresholds = precision_recall_curve(y_true, p)

# Example: pick the smallest threshold that achieves 90% recall
target_recall = 0.90
idx = np.where(rec >= target_recall)[0][-1]
chosen_threshold = thresholds[max(idx - 1, 0)]
print(chosen_threshold)
```

## Sanity checks (confirm calibration is applied)

- `python scripts/calibrate.py` should write `models/final/bundle_calibrated_*.pkl`.
- `python scripts/predict.py --calibrated` logs `Applied calibration: ...`.
- Predictions remain within `[0, 1]` (logged to `logs/prediction.log`).

## Implementation details (where to read the code)

- Calibration logic: `src/evaluation/calibration.py`
- CLI tool: `scripts/calibrate.py`
- Applying calibration at inference time: `scripts/predict.py` (`--calibrated`)
