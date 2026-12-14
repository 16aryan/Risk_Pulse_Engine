#!/usr/bin/env bash
set -euo pipefail

echo "Starting RiskPulse Engine Docker demo..."
if ! docker info >/dev/null 2>&1; then
  echo "Docker daemon is not running. Attempting to launch Docker Desktop..."
  open -a Docker || true
  for i in $(seq 1 30); do
    if docker info >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
fi

docker compose up --build -d

echo ""
echo "RiskPulse Engine is running:"
echo "  - Streamlit Live Demo: http://localhost:8501"
echo "  - FastAPI Swagger UI:  http://localhost:8000/docs"
echo "  - Stop demo:           docker compose down"
