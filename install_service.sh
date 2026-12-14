#!/bin/bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
USER_NAME=$(id -un)
test -x "$ROOT/.venv/bin/python"
test -d "$ROOT/yolo11n_320_ncnn_model"
sudo tee /etc/systemd/system/roadside-ai.service >/dev/null <<UNIT
[Unit]
Description=Roadside AI offline recorder
After=local-fs.target
[Service]
Type=simple
User=$USER_NAME
WorkingDirectory=$ROOT
ExecStart=$ROOT/.venv/bin/python -u $ROOT/roadside_ai.py
Restart=on-failure
RestartSec=5
TimeoutStopSec=40
[Install]
WantedBy=multi-user.target
UNIT
sudo systemctl daemon-reload
sudo systemctl enable --now roadside-ai.service
