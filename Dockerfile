# Kaggle Diabetes Prediction Challenge - Docker Environment
FROM python:3.10-slim

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Set working directory
WORKDIR /workspace

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency files
COPY requirements.txt .

# Install Python dependencies
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# Copy project files
COPY . .

# Install the project package so scripts can import `src` reliably.
RUN pip install -e .

# Create necessary directories
RUN mkdir -p data/raw data/processed data/features \
    models/checkpoints models/final \
    submissions logs reports/figures reports/metrics

# Set Kaggle credentials directory
RUN mkdir -p /root/.kaggle

# Default command
CMD ["bash"]
