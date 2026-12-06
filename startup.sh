#!/usr/bin/env bash
# ==============================================================================
# DocuVortex — Azure App Service (Linux) Lean ASGI Startup Script
# ==============================================================================
set -euo pipefail

echo "=========================================================="
echo " Starting DocuVortex on Azure App Service (Linux Code)..."
echo " Memory-Optimized Gunicorn ASGI Worker on Port 8000"
echo "=========================================================="

# Ensure upload and log directories exist
mkdir -p logs data/uploads

# Execute Gunicorn with single UvicornWorker to conserve F1 RAM (< 180MB) and CPU quota
exec gunicorn app:app \
    --worker-class uvicorn.workers.UvicornWorker \
    --workers 1 \
    --bind 0.0.0.0:8000 \
    --timeout 240 \
    --graceful-timeout 30 \
    --keep-alive 65 \
    --access-logfile - \
    --error-logfile -
