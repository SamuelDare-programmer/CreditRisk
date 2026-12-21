# Credit Risk Scoring System
# Multi-service Docker image for FastAPI backend and Streamlit frontend
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy runtime requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy only required application code, ML source, and serialized artefacts
COPY app/ ./app/
COPY ml/__init__.py ./ml/__init__.py
COPY ml/src/ ./ml/src/
COPY ml/artefacts/ ./ml/artefacts/
COPY streamlit_app.py .

# Create data directory for SQLite database
RUN mkdir -p ./data

# Copy and configure startup script
COPY start.sh /start.sh
RUN chmod +x /start.sh

# Run as a non-root user
RUN adduser --disabled-password --gecos "" appuser \
    && chown -R appuser:appuser /app /start.sh
USER appuser

# Expose ports for FastAPI (8000) and Streamlit (8501)
EXPOSE 8000 8501

CMD ["/start.sh"]
