# Kaggle Diabetes Prediction Challenge
## Playground Series - Season 5, Episode 12

![Python](https://img.shields.io/badge/python-3.10-blue.svg)
![Docker](https://img.shields.io/badge/docker-ready-brightgreen.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

**Competition Goal:** Predict the probability that a patient will be diagnosed with diabetes

**Evaluation Metric:** ROC-AUC (Area Under the Receiver Operating Characteristic Curve)  
* **Why ROC-AUC?**  
ROC-AUC evaluates how well the model separates patients with diabetes from those without across the full range of predicted probabilities. It is threshold‑independent, making it a strong choice for probability‑based predictions where the goal is to rank patients by risk rather than commit to a single decision boundary.

**Deadline:** See the Kaggle competition page

---

## 🚀 Quick Start

### Option 1: Docker (Recommended)

```bash
# Clone repository
git clone <your-repo-url>
cd Diabetes-Prediction-Challenge

# Ensure Kaggle API credentials exist on your host at:
#   ~/.kaggle/kaggle.json
# (docker-compose mounts ~/.kaggle into the container as /root/.kaggle)

# Build and run Docker container
make docker-build
make docker-up

# Download competition data
make download

# Run full pipeline
make pipeline
```

### Option 2: Conda Environment

```bash
# Create conda environment
conda env create -f environment.yml
conda activate diabetes-pred-s5e12

# Install this repo as a package (fixes `ModuleNotFoundError: No module named 'src'`)
pip install -e .

# Download competition data
make download

# Run training
make train
```

### Option 3: Pip Installation

```bash
# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
pip install -e .

# Download data and train
make download
make train
```

---

## 📁 Project Structure

```
diabetes-prediction-challenge/
├── README.md                 # This file
├── RUNBOOK.md                # Copy/paste run commands
├── SETUP_GUIDE.md            # Longer setup notes
├── LICENSE                   # MIT license
├── Makefile                  # Automation commands
├── Dockerfile                # Docker configuration
├── docker-compose.yml        # Multi-container setup
├── environment.yml           # Conda environment
├── requirements.txt          # Python dependencies
├── pyproject.toml            # Packaging (editable install)
├── .flake8                   # Lint config
├── .gitignore               # Git ignore patterns
├── .github/                  # CI (GitHub Actions)
│   └── workflows/ci.yml
│
├── config/                  # Configuration files
│   ├── config.yaml          # Model & training config
│   └── paths.yaml           # Common directories (optional)
│
├── data/                    # Data directory
│   ├── raw/                 # Raw Kaggle data
│   ├── processed/           # Preprocessed data
│   └── features/            # Engineered features
│
├── notebooks/               # Jupyter notebooks
│   ├── 01_eda.ipynb        # Exploratory analysis
│   ├── 02_feature_engineering.ipynb
│   ├── 03_model_experiments.ipynb
│   ├── 04_calibration.ipynb # Probability calibration walkthrough
│   └── 05_external_validation.ipynb # Frozen-model external validation
│
├── src/                     # Source code
│   ├── config.py            # Config + repo-root path helpers
│   ├── data/               # Data processing
│   │   ├── data_loader.py  # CSV loading helpers
│   │   ├── preprocessor.py
│   │   ├── feature_engineer.py
│   │   └── pipeline.py
│   ├── models/             # Model implementations
│   │   ├── xgboost_model.py
│   │   ├── lightgbm_model.py
│   │   ├── catboost_model.py
│   │   └── ensemble.py
│   ├── evaluation/         # Evaluation utilities
│   │   ├── metrics.py
│   │   └── cross_validation.py
│   └── utils/              # Utility functions
│       ├── logger.py
│       └── reproducibility.py
│
├── scripts/                # Executable scripts
│   ├── train.py           # Training pipeline
│   ├── evaluate.py        # Evaluation pipeline
│   ├── predict.py         # Prediction pipeline
│   └── submit.py          # Submission creation
│
├── tests/                 # Unit tests
│   ├── test_data_loader.py
│   ├── test_feature_engineer.py
│   ├── test_preprocessor.py
│   ├── test_pipeline.py
│   ├── test_models.py
│   └── test_cross_validation.py
│
├── models/                # Saved models
│   ├── checkpoints/       # Training checkpoints
│   └── final/             # Final trained models
│
├── submissions/           # Submission files
├── logs/                  # Training logs
└── reports/               # Analysis reports
    ├── figures/           # Visualizations
    └── metrics/           # Performance metrics
```

---

## 🛠️ Makefile Commands

| Command | Description |
|---------|-------------|
| `make help` | Show all available commands |
| `make setup` | Set up conda environment |
| `make setup-pip` | Install deps + editable package |
| `make download` | Download Kaggle competition data |
| `make docker-build` | Build Docker image |
| `make docker-up` | Start Docker containers |
| `make docker-down` | Stop Docker containers |
| `make jupyter` | Launch Jupyter notebook server |
| `make train` | Train all models with CV |
| `make calibrate` | Fit probability calibration |
| `make evaluate` | Evaluate model performance |
| `make predict` | Generate predictions |
| `make submit` | Create submission file |
| `make external-validate` | Score on external labeled dataset |
| `make test` | Run unit tests |
| `make lint` | Run code linting |
| `make format` | Format code with black |
| `make pipeline` | Run full pipeline (download → train → predict → submit) |
| `make clean` | Clean generated files |

---

## 🧪 Model Architecture

### Ensemble Approach

We use a **3-model ensemble** with 5-fold stratified cross-validation:

1. **XGBoost** - Extreme Gradient Boosting
   - Tree-based ensemble method
   - Excellent for structured/tabular data
   - Handles missing values automatically

2. **LightGBM** - Light Gradient Boosting Machine
   - Fast and efficient
   - Leaf-wise tree growth
   - Lower memory usage

3. **CatBoost** - Categorical Boosting
   - Handles categorical features natively
   - Resistant to overfitting
   - Built-in ordered boosting

### Class Imbalance Handling

- **SMOTE (Synthetic Minority Over-sampling Technique)**
  - Generates synthetic samples for minority class
  - Applied during training only
  - Improves model sensitivity

### Feature Engineering

Key engineered features:
- **BMI**: `bmi_category`, `bmi_squared`, `is_obese`
- **Age**: `age_squared`, `is_age_45_plus`, `age_bmi_interaction`
- **Lifestyle**: `activity_minutes_per_day`, `meets_activity_guideline`, `sleep_deviation_from_7h`, `short_sleep`, `high_screen_time`
- **Blood pressure**: `pulse_pressure`, `mean_arterial_pressure`, `hypertension_flag`, `age_systolic_interaction`
- **Lipids**: `non_hdl_cholesterol`, `total_hdl_ratio`, `ldl_hdl_ratio`, `triglycerides_hdl_ratio`, `log_triglycerides`
- **Anthropometrics**: `high_waist_to_hip`, `bmi_waist_ratio_interaction`
- **Interpretability**: `risk_factor_count` (count of common risk flags)

---

## 📊 Expected Dataset Features

The S5E12 dataset is already feature-rich. `data/raw/train.csv` includes columns like:

- **Vitals & labs**: `bmi`, `waist_to_hip_ratio`, `systolic_bp`, `diastolic_bp`, `heart_rate`, `cholesterol_total`, `hdl_cholesterol`, `ldl_cholesterol`, `triglycerides`
- **Lifestyle**: `alcohol_consumption_per_week`, `physical_activity_minutes_per_week`, `diet_score`, `sleep_hours_per_day`, `screen_time_hours_per_day`, `smoking_status`
- **Demographics**: `age`, `gender`, `ethnicity`, `education_level`, `income_level`, `employment_status`
- **History flags**: `family_history_diabetes`, `hypertension_history`, `cardiovascular_history`

---

## 🎯 Training Pipeline

```bash
# Step-by-step execution

# 1. Download data
make download

# 2. Train models (includes preprocessing, feature engineering, CV)
make train

# Quick iteration example (smaller model budgets on a data sample)
python scripts/train.py --fast --nrows 50000 --n-splits 2

# 3. Generate predictions on test set
make predict

# 4. Create submission file
make submit

# Or run everything at once:
make pipeline
```

### Training Details

- **Cross-Validation:** 5-fold Stratified K-Fold
- **Evaluation Metric:** ROC-AUC
- **Early Stopping:** 50 rounds
- **SMOTE Resampling:** Applied per fold
- **Model Checkpointing:** Automatic saving

### How the pipeline avoids leakage

- All preprocessing + feature engineering is **fit inside each CV fold** (`src/evaluation/cross_validation.py`), then reused for that fold’s validation split.
- The trained fold artifacts (models + transformers + feature columns) are saved into a single `bundle_*.pkl`, which `scripts/predict.py` uses for consistent test-time transformation.

---

## 🐳 Docker Usage

### Build and Run

```bash
# Build Docker image
docker-compose build

# Start development container
docker-compose up -d diabetes-pred

# Access container shell
docker-compose exec diabetes-pred bash

# Start Jupyter notebook (accessible at localhost:8888)
docker-compose up jupyter
```

### Environment Variables

Create `.env` file:

```bash
KAGGLE_USERNAME=your_username
KAGGLE_KEY=your_api_key
```

---

## 🧬 Reproducibility

All random seeds are controlled for reproducibility:

- Python `random` module: seed = 42
- NumPy: seed = 42
- XGBoost: seed = 42
- LightGBM: seed = 42
- CatBoost: seed = 42
- Scikit-learn: random_state = 42

---

## 📈 Model Performance Tracking

Logs are saved to:
- `logs/training.log` - Training progress
- `logs/prediction.log` - Prediction generation
- `models/final/` - Trained model artifacts

---

## 🎛️ Probability Calibration

If you care about probabilities you can trust (not just ranking), use the built-in calibration workflow:
- `CALIBRATION.md` (step-by-step)
- `notebooks/04_calibration.ipynb` (visual walkthrough)
- `make calibrate`
- `python scripts/predict.py --calibrated`

---

## 🌍 External Validation (Optional)

External validation evaluates the frozen Kaggle-trained model on a different labeled dataset to sanity-check
generalization and probability quality.

- Notebook walkthrough: `notebooks/05_external_validation.ipynb`
- Repeatable script: `python scripts/external_validate.py --plot`

> Kaggle note: external data usage may be restricted for leaderboard submissions; use this for learning/real-world
> evaluation unless the rules explicitly allow it.

---

## 🧪 Testing

```bash
# Run all tests
make test

# Run specific test
pytest tests/test_data_loader.py -v
```

---

## 📝 Code Quality

```bash
# Format code
make format

# Lint code
make lint

# If you prefer without activating a venv:
# PYTHON=.venv/bin/python make lint
```

---

## 🏆 Competition Tips

1. **Feature Engineering is Key**
   - Domain knowledge matters
   - Create interaction features
   - Try polynomial features

2. **Handle Class Imbalance**
   - Use SMOTE/ADASYN
   - Try class weights
   - Monitor precision-recall balance

3. **Cross-Validation Strategy**
   - Use stratified k-fold
   - Check for overfitting
   - Monitor CV std deviation

4. **Ensemble Methods**
   - Combine diverse models
   - Try stacking/blending
   - Weight models by performance

5. **ROC-AUC Optimization**
   - Probability calibration (see `CALIBRATION.md`)
   - Use appropriate eval metric
   - Monitor at different thresholds

---

## 📚 Resources

- [Kaggle Competition](https://www.kaggle.com/competitions/playground-series-s5e12)
- [ROC-AUC Explained](https://scikit-learn.org/stable/modules/model_evaluation.html#roc-metrics)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [LightGBM Documentation](https://lightgbm.readthedocs.io/)
- [CatBoost Documentation](https://catboost.ai/docs/)
- [SMOTE Paper](https://arxiv.org/abs/1106.1813)

---

## 🤝 Contributing

Feel free to submit issues and enhancement requests!

---

## 📄 License

MIT License - see `LICENSE`

---

## 👤 Author

**NextGen AI (nxtg.ai)**
- Focus: reproducible ML systems and applied AI

---

## 🎓 Learning Outcomes

This project demonstrates:
- ✅ Production-grade ML project structure
- ✅ Docker containerization
- ✅ Automated workflows with Makefiles
- ✅ Cross-validation best practices
- ✅ Ensemble learning techniques
- ✅ Class imbalance handling
- ✅ Feature engineering strategies
- ✅ Reproducible research
- ✅ Clean code principles
- ✅ CI/CD readiness

---

**Good luck in the competition!**
