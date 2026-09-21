# Production Dockerfile for FAITH-XAI (Render / Hugging Face Space)
# Pinned to Python 3.10 (minor version of development venv 3.10.11)
FROM python:3.10-slim

WORKDIR /app

# Set non-interactive debian frontend and python unbuffered logs
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# Install minimal build tools if needed
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy and install pinned requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY app.py .
COPY src/ src/
COPY templates/ templates/
COPY static/ static/
COPY models/ models/
COPY artifacts/ artifacts/

# Configure production environment
ENV PORT=7860 \
    HOST=0.0.0.0 \
    AUDIT_MODE_ENABLED=false \
    FEEDBACK_ENABLED=false \
    FLASK_DEBUG=0

EXPOSE 7860

# Run with Gunicorn: 1 worker, 4 threads, binding dynamically to $PORT (default 7860)
CMD gunicorn -w 1 --threads 4 -b 0.0.0.0:${PORT:-7860} app:app
