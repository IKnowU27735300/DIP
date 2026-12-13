# ==============================================================================
# OrthoScan AI — Tibia & Fibula Bone Fracture DIP System Containerfile
# Course: DSC4019 Digital Image Processing | M.Tech Data Science
# Student: Anish Inamadar
# Merges Python DIP Backend with HTML/CSS/JS Frontend into a Single Deployable Image
# ==============================================================================

FROM python:3.11-slim AS runtime

# Set environment flags
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg \
    PORT=5000 \
    APP_HOME=/app

# Install minimal OS dependencies required by OpenCV and scientific image libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR ${APP_HOME}

# Layer 1: Python dependencies (cached across source code edits)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Layer 2: Core DIP application, dataset, pretrained models, and static HTML/CSS/JS frontend
COPY src/ ./src/
COPY data/ ./data/
COPY outputs/models/ ./outputs/models/
COPY frontend/ ./frontend/
COPY config.py .
COPY server.py .

# Expose web application port
EXPOSE 5000

# Health check to ensure service readiness
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:${PORT}/api/dataset/inventory || exit 1

# Production WSGI server command (Gunicorn serving Flask + static frontend on $PORT)
CMD exec gunicorn --bind 0.0.0.0:${PORT} --workers 2 --threads 4 --timeout 120 server:app
