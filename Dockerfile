# ============================================
# ScholarPipe - Dockerfile
# Multi-stage build for production deployment
# ============================================

FROM python:3.11-slim AS base

# System dependencies for PDF processing
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    tesseract-ocr \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download spacy model
RUN python -m spacy download en_core_web_sm || true

# Copy application code
COPY . .

# Create data directories
RUN mkdir -p data/uploads data/processed data/embeddings

# Expose ports
EXPOSE 8000 8501

# Health check
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default: run both API and UI
CMD ["python", "run.py"]
