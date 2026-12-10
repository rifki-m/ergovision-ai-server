#!/usr/bin/env bash
set -euo pipefail

source .venv/bin/activate
echo "Menjalankan ErgoVision AI Server di http://0.0.0.0:8000 ..."
exec uvicorn app.main:app --host 0.0.0.0 --port 8000
