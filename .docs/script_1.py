
# Create detailed configuration files

# 1. Environment.yml for Conda
environment_yml = """name: diabetes-pred-s5e12
channels:
  - conda-forge
  - defaults
dependencies:
  - python=3.10
  - pip>=23.0
  - numpy>=1.24.0
  - pandas>=2.0.0
  - scikit-learn>=1.3.0
  - matplotlib>=3.7.0
  - seaborn>=0.12.0
  - jupyter>=1.0.0
  - notebook>=7.0.0
  - ipykernel>=6.25.0
  - pip:
      - xgboost>=2.0.0
      - lightgbm>=4.1.0
      - catboost>=1.2.0
      - shap>=0.43.0
      - optuna>=3.4.0
      - imbalanced-learn>=0.11.0
      - kaggle>=1.5.16
      - pyyaml>=6.0
      - python-dotenv>=1.0.0
      - tqdm>=4.66.0
      - pytest>=7.4.0
      - black>=23.0.0
      - flake8>=6.1.0
      - mlflow>=2.8.0
"""

# 2. Requirements.txt (for pip-only installation)
requirements_txt = """# Core ML Libraries
numpy>=1.24.0
pandas>=2.0.0
scikit-learn>=1.3.0

# Gradient Boosting Models
xgboost>=2.0.0
lightgbm>=4.1.0
catboost>=1.2.0

# Data Visualization
matplotlib>=3.7.0
seaborn>=0.12.0
plotly>=5.17.0

# ML Utilities
shap>=0.43.0
optuna>=3.4.0
imbalanced-learn>=0.11.0

# Kaggle Integration
kaggle>=1.5.16

# Configuration & Utils
pyyaml>=6.0
python-dotenv>=1.0.0
tqdm>=4.66.0

# Testing & Quality
pytest>=7.4.0
black>=23.0.0
flake8>=6.1.0

# Experiment Tracking
mlflow>=2.8.0
wandb>=0.16.0

# Jupyter
jupyter>=1.0.0
notebook>=7.0.0
ipykernel>=6.25.0
"""

# 3. Dockerfile
dockerfile = """# Kaggle Diabetes Prediction Challenge - Docker Environment
FROM python:3.10-slim

# Set environment variables
ENV PYTHONUNBUFFERED=1 \\
    PYTHONDONTWRITEBYTECODE=1 \\
    PIP_NO_CACHE_DIR=1 \\
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Set working directory
WORKDIR /workspace

# Install system dependencies
RUN apt-get update && apt-get install -y \\
    build-essential \\
    git \\
    curl \\
    && rm -rf /var/lib/apt/lists/*

# Copy dependency files
COPY requirements.txt .

# Install Python dependencies
RUN pip install --upgrade pip && \\
    pip install -r requirements.txt

# Copy project files
COPY . .

# Create necessary directories
RUN mkdir -p data/raw data/processed data/features \\
    models/checkpoints models/final \\
    submissions logs reports/figures reports/metrics

# Set Kaggle credentials directory
RUN mkdir -p /root/.kaggle

# Default command
CMD ["bash"]
"""

# 4. docker-compose.yml
docker_compose = """version: '3.8'

services:
  diabetes-pred:
    build:
      context: .
      dockerfile: Dockerfile
    container_name: diabetes-prediction-s5e12
    volumes:
      - .:/workspace
      - ~/.kaggle:/root/.kaggle:ro
    environment:
      - KAGGLE_USERNAME=${KAGGLE_USERNAME}
      - KAGGLE_KEY=${KAGGLE_KEY}
    working_dir: /workspace
    command: bash
    stdin_open: true
    tty: true
    
  jupyter:
    build:
      context: .
      dockerfile: Dockerfile
    container_name: diabetes-pred-jupyter
    ports:
      - "8888:8888"
    volumes:
      - .:/workspace
      - ~/.kaggle:/root/.kaggle:ro
    environment:
      - KAGGLE_USERNAME=${KAGGLE_USERNAME}
      - KAGGLE_KEY=${KAGGLE_KEY}
    working_dir: /workspace
    command: jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser --allow-root
"""

# 5. Makefile
makefile = """# Kaggle Diabetes Prediction Challenge - Makefile
# Automation for Docker, environment setup, and ML workflows

.PHONY: help setup download train evaluate submit clean test lint format

# Variables
COMPETITION_NAME = playground-series-s5e12
PROJECT_NAME = diabetes-prediction-s5e12
DOCKER_IMAGE = $(PROJECT_NAME):latest
PYTHON = python3

# Default target
help:
\t@echo "Available commands:"
\t@echo "  make setup         - Set up the complete environment"
\t@echo "  make download      - Download Kaggle competition data"
\t@echo "  make docker-build  - Build Docker image"
\t@echo "  make docker-up     - Start Docker containers"
\t@echo "  make docker-down   - Stop Docker containers"
\t@echo "  make jupyter       - Launch Jupyter notebook"
\t@echo "  make train         - Train models"
\t@echo "  make evaluate      - Evaluate model performance"
\t@echo "  make predict       - Generate predictions"
\t@echo "  make submit        - Create submission file"
\t@echo "  make test          - Run tests"
\t@echo "  make lint          - Run linting"
\t@echo "  make format        - Format code"
\t@echo "  make clean         - Clean generated files"

# Environment setup
setup:
\t@echo "Setting up environment..."
\tconda env create -f environment.yml || conda env update -f environment.yml
\t@echo "Environment setup complete!"

setup-pip:
\t@echo "Setting up with pip..."
\tpip install -r requirements.txt
\t@echo "Pip installation complete!"

# Docker commands
docker-build:
\t@echo "Building Docker image..."
\tdocker-compose build
\t@echo "Docker build complete!"

docker-up:
\t@echo "Starting Docker containers..."
\tdocker-compose up -d diabetes-pred
\t@echo "Containers started!"

docker-down:
\t@echo "Stopping Docker containers..."
\tdocker-compose down
\t@echo "Containers stopped!"

docker-shell:
\t@echo "Opening shell in container..."
\tdocker-compose exec diabetes-pred bash

jupyter:
\t@echo "Starting Jupyter notebook..."
\tdocker-compose up jupyter

# Kaggle data download
download:
\t@echo "Downloading competition data..."
\tmkdir -p data/raw
\tkaggle competitions download -c $(COMPETITION_NAME) -p data/raw
\tunzip -o data/raw/$(COMPETITION_NAME).zip -d data/raw || true
\t@echo "Data download complete!"

# Training pipeline
train:
\t@echo "Training models..."
\t$(PYTHON) scripts/train.py
\t@echo "Training complete!"

# Evaluation
evaluate:
\t@echo "Evaluating models..."
\t$(PYTHON) scripts/evaluate.py
\t@echo "Evaluation complete!"

# Prediction
predict:
\t@echo "Generating predictions..."
\t$(PYTHON) scripts/predict.py
\t@echo "Predictions generated!"

# Submission
submit:
\t@echo "Creating submission file..."
\t$(PYTHON) scripts/submit.py
\t@echo "Submission file created in submissions/ directory"

# Testing and quality
test:
\t@echo "Running tests..."
\tpytest tests/ -v
\t@echo "Tests complete!"

lint:
\t@echo "Running linting..."
\tflake8 src/ scripts/ tests/
\t@echo "Linting complete!"

format:
\t@echo "Formatting code..."
\tblack src/ scripts/ tests/
\t@echo "Code formatted!"

# Full pipeline
pipeline: download train evaluate predict submit
\t@echo "Full pipeline executed successfully!"

# Cleanup
clean:
\t@echo "Cleaning generated files..."
\tfind . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
\tfind . -type f -name "*.pyc" -delete 2>/dev/null || true
\tfind . -type f -name "*.pyo" -delete 2>/dev/null || true
\tfind . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
\tfind . -type d -name ".ipynb_checkpoints" -exec rm -rf {} + 2>/dev/null || true
\trm -rf logs/*.log 2>/dev/null || true
\t@echo "Cleanup complete!"

clean-data:
\t@echo "Cleaning data directories..."
\trm -rf data/processed/* data/features/*
\t@echo "Data cleaned!"

clean-models:
\t@echo "Cleaning model checkpoints..."
\trm -rf models/checkpoints/* logs/*
\t@echo "Models cleaned!"

clean-all: clean clean-data clean-models
\t@echo "Complete cleanup done!"
"""

# 6. .gitignore
gitignore = """# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg

# Jupyter Notebook
.ipynb_checkpoints
*.ipynb_checkpoints/

# Environment
.env
.venv
env/
venv/
ENV/
env.bak/
venv.bak/

# IDE
.vscode/
.idea/
*.swp
*.swo
*~

# Data
data/raw/*.csv
data/raw/*.zip
data/processed/*.csv
data/features/*.csv
*.h5
*.pkl
*.pickle

# Models
models/checkpoints/*.pkl
models/checkpoints/*.joblib
models/final/*.pkl
*.model

# Logs
logs/*.log
logs/*.txt
*.log

# Submissions
submissions/*.csv

# OS
.DS_Store
Thumbs.db

# Kaggle
.kaggle/

# MLflow
mlruns/
mlartifacts/
"""

# Save all files to a CSV for download
import csv

files_data = [
    ["filename", "content", "description"],
    ["environment.yml", environment_yml, "Conda environment configuration"],
    ["requirements.txt", requirements_txt, "Python dependencies"],
    ["Dockerfile", dockerfile, "Docker container configuration"],
    ["docker-compose.yml", docker_compose, "Docker Compose multi-container setup"],
    ["Makefile", makefile, "Build automation and workflow commands"],
    [".gitignore", gitignore, "Git ignore patterns"]
]

# Create CSV
with open('kaggle_diabetes_config_files.csv', 'w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerows(files_data)

print("=" * 80)
print("CONFIGURATION FILES CREATED")
print("=" * 80)
print("Files saved to: kaggle_diabetes_config_files.csv")
print("\nGenerated files:")
for row in files_data[1:]:
    print(f"  ✓ {row[0]} - {row[2]}")
