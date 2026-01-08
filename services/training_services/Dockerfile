# -----------------------------------
# Base image
# -----------------------------------
FROM python:3.10-slim

# -----------------------------------
# Environment variables
# -----------------------------------
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# -----------------------------------
# Working directory
# -----------------------------------
WORKDIR /app

# -----------------------------------
# System dependencies (for numpy, sklearn, xgboost)
# -----------------------------------
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# -----------------------------------
# Install Python dependencies
# -----------------------------------
COPY requirements.txt .

RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# -----------------------------------
# Copy training service code
# -----------------------------------
COPY . .

# -----------------------------------
# Create required runtime directories
# -----------------------------------
RUN mkdir -p artifacts final_model logs

# -----------------------------------
# Run training pipeline
# -----------------------------------
CMD ["python", "main.py"]
