FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# -------------------------------
# System dependencies (xgboost)
# -------------------------------
RUN apt-get update && apt-get install -y \
    build-essential \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# -------------------------------
# Working directory
# -------------------------------
WORKDIR /app

# -------------------------------
# Install Python dependencies
# -------------------------------
COPY services/serving_service/requirements.txt ./requirements.txt

RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# -------------------------------
# Copy project code
# -------------------------------
COPY . .

# -------------------------------
# Expose port
# -------------------------------
EXPOSE 8000

# -------------------------------
# Start FastAPI
# -------------------------------
CMD ["uvicorn", "services.serving_service.app:app", "--host", "0.0.0.0", "--port", "8000"]
