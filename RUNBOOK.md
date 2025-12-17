# Runbook: Kaggle Diabetes Prediction (S5E12)

This repo is set up so you can go from **fresh environment → trained models → Kaggle submission** with a small set of commands.

## ✅1) Prereqs

- Kaggle API credentials available either as:
  - `kaggle.json` in `C:\Users\<you>\.kaggle\kaggle.json` (Windows) or `~/.kaggle/kaggle.json` (Linux/Mac), or
  - env vars `KAGGLE_USERNAME` and `KAGGLE_KEY`.
- Data files expected at:
  - `data/raw/train.csv`
  - `data/raw/test.csv`
- Main config: `config/config.yaml`

## ✅2) Environment (pick one)

### Docker (recommended)

1. `docker compose build`
2. `docker compose up -d diabetes-pred`
3. `docker compose exec diabetes-pred bash`

Then run the remaining steps inside the container.

### Conda

1. `conda env create -f environment.yml`
2. `conda activate diabetes-pred-s5e12`

### ✅Pip/venv

1. Create a virtual env (recommended: Python 3.10 to match Kaggle/Docker): `python3.10 -m venv .venv`
2. Activate it (`source .venv/bin/activate` on Linux/Mac, `.venv\\Scripts\\activate` on Windows)
3. Install deps: `pip install -r requirements.txt`
4. Install the repo package (editable): `pip install -e .`

> Note: `imbalanced-learn` currently requires `scikit-learn < 1.8` (pinned in `requirements.txt`). If you see an ImportError around `_is_pandas_df`, your environment has an incompatible scikit-learn version.

## ✅3) Download Kaggle data

`kaggle competitions download -c playground-series-s5e12 -p data/raw`

Unzip into `data/raw/` so `train.csv` and `test.csv` exist.

## 4) Train (creates a reusable bundle)

`python scripts/train.py`

> Tip: If you see `ModuleNotFoundError: No module named 'src'`, you likely skipped `pip install -e .` (editable install).

Outputs:
- `models/final/bundle_*.pkl` (models + per-fold fitted transformers + feature columns)
- logs in `logs/`

## 5) Evaluate (OOF ROC-AUC)

`python scripts/evaluate.py`

## 6) Predict (test set)

`python scripts/predict.py`

Outputs:
- `submissions/predictions.npy` (latest)
- `submissions/predictions_*.npy` (timestamped)

## 7) Create submission CSV

`python scripts/submit.py`

Outputs:
- `submissions/submission_*.csv`

## 8) Submit to Kaggle

`kaggle competitions submit -c playground-series-s5e12 -f submissions/submission_*.csv -m "baseline"`

## Notes

- The `Makefile` uses Unix tools (`mkdir -p`, `find`, etc.). On Windows, prefer running inside Docker/WSL, or run the Python scripts directly.
- Training is leakage-free: preprocessing/feature engineering is fit inside each CV fold, then reused for inference via the saved bundle.
