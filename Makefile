# Kaggle Diabetes Prediction Challenge - Makefile

.PHONY: help setup setup-pip download train calibrate evaluate predict submit external-validate pipeline test format lint clean clean-data clean-models clean-all

COMPETITION_NAME = playground-series-s5e12
PROJECT_NAME = diabetes-prediction-s5e12
DOCKER_IMAGE = $(PROJECT_NAME):latest
PYTHON ?= python

help:
	@echo "Available commands:"
	@echo "  make setup         - Set up conda environment"
	@echo "  make setup-pip     - Install deps + editable package"
	@echo "  make docker-build  - Build Docker image"
	@echo "  make docker-up     - Start Docker containers"
	@echo "  make docker-down   - Stop Docker containers"
	@echo "  make docker-shell  - Shell in container"
	@echo "  make jupyter       - Launch Jupyter notebook"
	@echo "  make download      - Download Kaggle competition data"
	@echo "  make train         - Train models (CV + bundle)"
	@echo "  make calibrate     - Fit probability calibration"
	@echo "  make evaluate      - Report OOF ROC-AUC"
	@echo "  make predict       - Generate predictions"
	@echo "  make submit        - Create submission CSV"
	@echo "  make external-validate - Score on external labeled dataset"
	@echo "  make pipeline      - Run download->train->evaluate->predict->submit"
	@echo "  make test          - Run unit tests"
	@echo "  make format        - Auto-format (black)"
	@echo "  make lint          - Lint (flake8 + black --check)"
	@echo "  make clean         - Clean python cache and logs"

setup:
	conda env create -f environment.yml || conda env update -f environment.yml

setup-pip:
	pip install -r requirements.txt
	pip install -e .

# Docker commands

docker-build:
	docker-compose build

docker-up:
	docker-compose up -d diabetes-pred

docker-down:
	docker-compose down

docker-shell:
	docker-compose exec diabetes-pred bash

jupyter:
	docker-compose up jupyter

# Kaggle data download (best run inside Docker/Linux)

download:
	mkdir -p data/raw
	kaggle competitions download -c $(COMPETITION_NAME) -p data/raw
	unzip -o data/raw/$(COMPETITION_NAME).zip -d data/raw || true

train:
	$(PYTHON) scripts/train.py

calibrate:
	$(PYTHON) scripts/calibrate.py

evaluate:
	$(PYTHON) scripts/evaluate.py

predict:
	$(PYTHON) scripts/predict.py

submit:
	$(PYTHON) scripts/submit.py

external-validate:
	$(PYTHON) scripts/external_validate.py --plot

pipeline: download train evaluate predict submit
	@echo "Full pipeline completed"

test:
	$(PYTHON) -m pytest -q

format:
	$(PYTHON) -m black src scripts tests

lint:
	$(PYTHON) -m black --check src scripts tests
	$(PYTHON) -m flake8 src scripts tests

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type f -name "*.pyo" -delete 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	rm -rf logs/*.log 2>/dev/null || true

clean-data:
	rm -rf data/processed/* data/features/*

clean-models:
	rm -rf models/checkpoints/* models/final/* models/artifacts/* logs/*

clean-all: clean clean-data clean-models
	@echo "Complete cleanup done"
