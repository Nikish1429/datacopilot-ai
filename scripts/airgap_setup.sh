#!/usr/bin/env bash
# Prepare DataCopilot AI for fully offline (air-gapped) deployment.
set -euo pipefail

MODEL="${1:-llama3}"

echo "[1/3] Building DataCopilot AI container image..."
docker compose build

echo "[2/3] Pulling local Ollama model '${MODEL}' (one-time download)..."
docker compose up -d ollama
docker exec -it datacopilot-ollama ollama pull "${MODEL}"

echo "[3/3] Starting air-gapped DataCopilot AI stack (internal network only)..."
docker compose up -d datacopilot-app

echo "Done! You can now disconnect from the internet."
echo "Open http://127.0.0.1:8501 in your browser."
