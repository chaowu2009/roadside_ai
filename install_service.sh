#!/bin/bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
USER_NAME=$(id -un)
test -x "$ROOT/.venv/bin/python"
MODEL_SIZE=$("$ROOT/.venv/bin/python" -c 'import sys, yaml; print(int(yaml.safe_load(open(sys.argv[1]))["image_size"]))' "$ROOT/config.yaml")
test -d "$ROOT/model/yolo11n_${MODEL_SIZE}_ncnn_model" || {
    echo "Missing model: $ROOT/model/yolo11n_${MODEL_SIZE}_ncnn_model" >&2
    exit 1
}
YOLOV9_ROOT="$ROOT/model/yolov9"
if ! test -f "$YOLOV9_ROOT/models/yolo.py"; then
    if test -e "$YOLOV9_ROOT"; then
        echo "Incomplete YOLOv9 runtime directory: $YOLOV9_ROOT" >&2
        exit 1
    fi
    git clone --depth 1 --branch v0.1 \
        https://github.com/WongKinYiu/yolov9.git "$YOLOV9_ROOT"
fi
"$ROOT/.venv/bin/python" -m pip install -r "$ROOT/requirements.txt"
sudo -A tee /etc/systemd/system/roadside-ai.service >/dev/null <<UNIT
[Unit]
Description=Roadside AI mobile preview
After=network.target
[Service]
Type=simple
User=$USER_NAME
WorkingDirectory=$ROOT
ExecStart=$ROOT/.venv/bin/python -u $ROOT/run_with_server.py
Restart=on-failure
RestartSec=5
TimeoutStopSec=40
[Install]
WantedBy=multi-user.target
UNIT
sudo -A systemctl daemon-reload
sudo -A systemctl enable roadside-ai.service
sudo -A systemctl restart roadside-ai.service
