#!/usr/bin/env bash
set -euo pipefail

echo "=========================================="
echo " ErgoVision AI - Ubuntu Server Setup"
echo "=========================================="

echo "[1/5] Install paket sistem (python3-venv, ffmpeg, OpenCV deps)..."
sudo apt-get update -y
sudo apt-get install -y python3 python3-venv python3-pip ffmpeg libgl1 libglib2.0-0

echo "[2/5] Membuat Python virtual environment (.venv)..."
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

echo "[3/5] Install PyTorch CPU-only (ringan untuk VirtualBox)..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

echo "[4/5] Install dependency aplikasi & YOLOv5..."
pip install -r requirements.txt
# Pastikan huggingface-hub & setuptools tetap sesuai versi kompatibel yolov5 7.0.13
pip install --force-reinstall "huggingface-hub==0.24.7" "setuptools<81"

echo "[5/5] Verifikasi pemuatan model small640.pt..."
python3 -c "from pathlib import Path; from app.inference import ErgoVisionEngine; e = ErgoVisionEngine(Path('models/small640.pt')); print('MODEL OK:', e.info()['architecture'], e.info()['classes'])"

chmod +x run.sh
echo ""
echo "=========================================="
echo " Setup selesai! Jalankan server dengan:"
echo "   ./run.sh"
echo " Lalu buka browser di komputer lab:"
echo "   http://localhost:8000"
echo "=========================================="
