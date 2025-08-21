# Dockerfile for GenAI Framework
FROM python:3.11-slim

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONPATH=/app

# Set work directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    git \
    gcc \
    g++ \
    libc6-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better Docker layer caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Create necessary directories for data persistence
RUN mkdir -p /app/logs /app/cache /app/data /app/chroma_db /app/embedding_cache /app/faiss_indexes

# Create non-root user for security
RUN useradd --create-home --shell /bin/bash genai && \
    chown -R genai:genai /app

# Set permissions for scripts
RUN chmod +x /app/scripts/* || true

# Switch to non-root user
USER genai

# Expose ports (API server and metrics)
EXPOSE 8000 8080

# Health check for API server
HEALTHCHECK --interval=30s --timeout=30s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default command - run API server
CMD ["python", "api_server.py"]
