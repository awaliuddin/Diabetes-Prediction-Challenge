
# Create step-by-step setup guide and quick reference

setup_guide = '''# KAGGLE DIABETES PREDICTION - COMPLETE SETUP GUIDE
## Playground Series S5E12

---

## 🎯 STEP-BY-STEP SETUP INSTRUCTIONS

### OPTION A: Docker Setup (Recommended for Production)

#### Step 1: Prerequisites
```bash
# Install Docker Desktop
# Download from: https://www.docker.com/products/docker-desktop

# Verify installation
docker --version
docker-compose --version
```

#### Step 2: Setup Kaggle Credentials
```bash
# Get your Kaggle API credentials
# 1. Go to https://www.kaggle.com/account
# 2. Scroll to "API" section
# 3. Click "Create New API Token"
# 4. This downloads kaggle.json

# Place kaggle.json in correct location
# Linux/Mac:
mkdir -p ~/.kaggle
cp ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

# Windows:
# Place kaggle.json in C:\\Users\\<YourUsername>\\.kaggle\\
```

#### Step 3: Clone/Create Project
```bash
# Create project directory
mkdir diabetes-prediction-s5e12
cd diabetes-prediction-s5e12

# Copy all provided files to this directory:
# - Dockerfile
# - docker-compose.yml
# - Makefile
# - requirements.txt
# - All src/ scripts/
```

#### Step 4: Build and Run
```bash
# Build Docker image (takes 5-10 minutes first time)
make docker-build

# Start container
make docker-up

# Download competition data
make download

# Run full pipeline
make train
```

---

### OPTION B: Conda Setup (For Development)

#### Step 1: Install Miniconda/Anaconda
```bash
# Download Miniconda
# Linux/Mac:
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh

# Windows: Download from https://docs.conda.io/en/latest/miniconda.html
```

#### Step 2: Create Environment
```bash
# Navigate to project directory
cd diabetes-prediction-s5e12

# Create conda environment from yml
conda env create -f environment.yml

# Activate environment
conda activate diabetes-pred-s5e12

# Verify installation
python --version
pip list | grep xgboost
```

#### Step 3: Setup Kaggle CLI
```bash
# Kaggle credentials already installed via conda
# But still need kaggle.json file

# Linux/Mac:
mkdir -p ~/.kaggle
cp ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

# Test Kaggle CLI
kaggle competitions list
```

#### Step 4: Download Data and Train
```bash
# Download competition data
make download

# Or manually:
mkdir -p data/raw
kaggle competitions download -c playground-series-s5e12 -p data/raw
unzip data/raw/playground-series-s5e12.zip -d data/raw

# Train models
make train
```

---

### OPTION C: Pip/Virtualenv Setup (Lightweight)

#### Step 1: Create Virtual Environment
```bash
# Create project directory
mkdir diabetes-prediction-s5e12
cd diabetes-prediction-s5e12

# Create virtual environment
python3 -m venv venv

# Activate
# Linux/Mac:
source venv/bin/activate

# Windows:
venv\\Scripts\\activate
```

#### Step 2: Install Dependencies
```bash
# Upgrade pip
pip install --upgrade pip

# Install requirements
pip install -r requirements.txt

# Verify key packages
python -c "import xgboost; print(f'XGBoost: {xgboost.__version__}')"
python -c "import lightgbm; print(f'LightGBM: {lightgbm.__version__}')"
python -c "import catboost; print(f'CatBoost: {catboost.__version__}')"
```

#### Step 3: Setup Project Structure
```bash
# Create all necessary directories
mkdir -p data/{raw,processed,features}
mkdir -p models/{checkpoints,final}
mkdir -p logs submissions reports/{figures,metrics}
mkdir -p src/{data,models,evaluation,utils}
mkdir -p scripts tests notebooks config
```

#### Step 4: Run Pipeline
```bash
# Setup Kaggle credentials (same as above)
# Download data
make download

# Train
make train
```

---

## 🔧 TROUBLESHOOTING

### Issue: "kaggle: command not found"
```bash
# Solution: Install kaggle package
pip install kaggle

# Or with conda:
conda install -c conda-forge kaggle
```

### Issue: "Permission denied: kaggle.json"
```bash
# Solution: Fix permissions
chmod 600 ~/.kaggle/kaggle.json
```

### Issue: Docker build fails
```bash
# Solution 1: Increase Docker memory
# Docker Desktop → Settings → Resources → Memory (increase to 4GB+)

# Solution 2: Clean Docker cache
docker system prune -a
```

### Issue: "ModuleNotFoundError"
```bash
# Solution: Reinstall dependencies
pip install -r requirements.txt --force-reinstall

# Or with conda:
conda env remove -n diabetes-pred-s5e12
conda env create -f environment.yml
```

### Issue: Out of memory during training
```bash
# Solution: Reduce n_splits in cross-validation
# Edit scripts/train.py:
# Change: n_splits=5
# To: n_splits=3

# Or reduce data size for testing
```

---

## 📋 QUICK REFERENCE COMMANDS

### Essential Makefile Commands
```bash
make help              # Show all commands
make setup             # Setup conda environment
make download          # Download Kaggle data
make train             # Train models
make predict           # Generate predictions
make submit            # Create submission
make pipeline          # Run full pipeline
make clean             # Clean generated files
```

### Docker Commands
```bash
make docker-build      # Build image
make docker-up         # Start container
make docker-down       # Stop container
make docker-shell      # Access container shell
make jupyter           # Start Jupyter server
```

### Manual Execution (without Makefile)
```bash
# Download data
kaggle competitions download -c playground-series-s5e12 -p data/raw

# Train
python scripts/train.py

# Predict
python scripts/predict.py

# Submit
python scripts/submit.py
```

---

## ✅ VALIDATION CHECKLIST

Before submitting, verify:

- [ ] Kaggle credentials configured
- [ ] Competition data downloaded to `data/raw/`
- [ ] Training completed without errors
- [ ] Models saved to `models/final/`
- [ ] Predictions generated
- [ ] Submission file created in `submissions/`
- [ ] Submission has correct format:
  - Header: `id,diagnosed_diabetes`
  - Probabilities between 0 and 1
  - Number of rows matches test set

### Verify Submission Format
```bash
# Check submission file
python -c "
import pandas as pd
sub = pd.read_csv('submissions/submission_*.csv')
print(f'Shape: {sub.shape}')
print(f'Columns: {list(sub.columns)}')
print(f'Prob range: [{sub.diagnosed_diabetes.min():.4f}, {sub.diagnosed_diabetes.max():.4f}]')
print(sub.head())
"
```

---

## 🚀 DEPLOYMENT TO KAGGLE

### Submit via Website
1. Go to https://www.kaggle.com/competitions/playground-series-s5e12
2. Click "Submit Predictions"
3. Upload `submissions/submission_YYYYMMDD_HHMMSS.csv`
4. Add description
5. Click "Make Submission"

### Submit via CLI
```bash
kaggle competitions submit \\
  -c playground-series-s5e12 \\
  -f submissions/submission_YYYYMMDD_HHMMSS.csv \\
  -m "XGBoost + LightGBM + CatBoost ensemble with SMOTE"
```

---

## 📊 EXPECTED PERFORMANCE

### Baseline Performance
- **Simple Logistic Regression:** ~0.75 ROC-AUC
- **Random Forest:** ~0.80 ROC-AUC
- **Single XGBoost:** ~0.83 ROC-AUC

### Our Ensemble Target
- **XGBoost + LightGBM + CatBoost:** ~0.85-0.87 ROC-AUC
- **With SMOTE + Feature Engineering:** ~0.87-0.90 ROC-AUC
- **Top Leaderboard (for reference):** ~0.90+ ROC-AUC

### Improvement Strategies
1. Hyperparameter tuning with Optuna
2. Advanced feature engineering
3. Stacking/blending multiple models
4. Different sampling techniques
5. Threshold optimization

---

## 🔬 EXPERIMENT TRACKING

### Using MLflow (Optional)
```bash
# Start MLflow server
mlflow ui

# Access at: http://localhost:5000

# Track experiments in scripts/train.py:
import mlflow
mlflow.set_experiment("diabetes-prediction")
with mlflow.start_run():
    mlflow.log_params(params)
    mlflow.log_metrics({"roc_auc": score})
```

### Using Weights & Biases (Optional)
```bash
# Install
pip install wandb

# Login
wandb login

# Track in code:
import wandb
wandb.init(project="diabetes-s5e12")
wandb.log({"roc_auc": score})
```

---

## 🎓 NEXT STEPS

### After Initial Submission
1. Analyze feature importance
2. Try different ensemble methods
3. Hyperparameter optimization
4. Error analysis on predictions
5. Iterate on feature engineering

### Advanced Techniques
- Neural networks (TabNet, FT-Transformer)
- AutoML (AutoGluon, H2O)
- Pseudo-labeling
- Test-time augmentation
- Model stacking

---

## 📞 SUPPORT

### Resources
- Kaggle Discussion: https://www.kaggle.com/competitions/playground-series-s5e12/discussion
- Documentation Issues: Create GitHub issue
- Questions: Check Kaggle forums

---

**You're now ready to compete! Good luck! 🚀🦄**
'''

# Save setup guide
with open('kaggle_diabetes_SETUP_GUIDE.csv', 'w', newline='', encoding='utf-8') as f:
    import csv
    writer = csv.writer(f)
    writer.writerows([
        ["filename", "content"],
        ["SETUP_GUIDE.md", setup_guide]
    ])

print("=" * 80)
print("COMPLETE SETUP GUIDE CREATED")
print("=" * 80)
print("✓ SETUP_GUIDE.md - Step-by-step setup instructions")
print("\nFile saved to: kaggle_diabetes_SETUP_GUIDE.csv")
print("\nIncludes:")
print("  • Docker setup (Option A)")
print("  • Conda setup (Option B)")
print("  • Pip/virtualenv setup (Option C)")
print("  • Troubleshooting section")
print("  • Quick reference commands")
print("  • Validation checklist")
print("  • Kaggle submission guide")
print("  • Performance benchmarks")
print("  • Experiment tracking setup")
print("  • Advanced techniques")
