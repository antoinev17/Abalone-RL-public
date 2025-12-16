# Dockerfile for Abalone AlphaZero API
# Optimized for Cloud Run deployment

FROM python:3.10-slim

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PORT=8080

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Create app directory
WORKDIR /app

# Install Python dependencies
# Install PyTorch CPU first (from CPU-only index)
RUN pip install --no-cache-dir \
    torch==2.1.0+cpu \
    torchvision==0.16.0+cpu \
    --index-url https://download.pytorch.org/whl/cpu

# Install torch-geometric and dependencies
RUN pip install --no-cache-dir \
    torch-geometric==2.4.0 \
    torch-scatter \
    torch-sparse \
    -f https://data.pyg.org/whl/torch-2.1.0+cpu.html

# Install remaining dependencies
# Pin numpy<2 for PyTorch 2.1.0 compatibility
RUN pip install --no-cache-dir \
    fastapi==0.104.1 \
    uvicorn[standard]==0.24.0 \
    pydantic==2.5.2 \
    "numpy>=1.24.0,<2.0.0" \
    numba>=0.58.0 \
    gymnasium>=0.29.0

# Copy source code
# Backend API
COPY web/backend/inference.py /app/
COPY web/backend/main.py /app/

# Model code (only inference-relevant parts)
COPY src/environment/ /app/src/environment/
COPY src/mcts/ /app/src/mcts/
COPY src/models/ /app/src/models/
COPY src/utils/ /app/src/utils/

# Override __init__.py to avoid importing pytorch_lightning dependencies
RUN echo "# Minimal init for inference" > /app/src/models/__init__.py

# Copy checkpoint (should be stripped version ~20MB)
# Note: In production, you might want to download from GCS instead
COPY /reference_models/alphazero_size579_20251212_213502_checkpoint_50.pth.tar /app/checkpoint.pth.tar

# Set environment variables for inference
ENV CHECKPOINT_PATH=/app/checkpoint.pth.tar
ENV BOARD_SIZE=9
ENV MCTS_SIMS=50

# Expose port
EXPOSE 8080

# Run the API
CMD ["python", "main.py"]
