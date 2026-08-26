# syntax=docker/dockerfile:1.4
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY requirements.txt .

# Install Python dependencies with pip cache mount for ultra-fast repeated builds
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir -r requirements.txt

# Copy application source explicitly (so test/eval edits don't bust cache)
COPY app/ /app/app/
COPY dashboard/ /app/dashboard/
COPY evaluation/ /app/evaluation/

# Expose FastAPI / Dashboard port
EXPOSE 8000

ENV PYTHONPATH=/app

# Start server
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
