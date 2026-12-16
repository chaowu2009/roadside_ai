#!/bin/bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
USER_NAME=$(id -un)
test -x "$ROOT/.venv/bin/python"
"$ROOT/.venv/bin/python" -m pip install -r "$ROOT/requirements.txt"
MODEL_SIZE=$("$ROOT/.venv/bin/python" -c 'import sys, yaml; print(int(yaml.safe_load(open(sys.argv[1]))["image_size"]))' "$ROOT/config.yaml")
test -d "$ROOT/model/yolo11n_${MODEL_SIZE}_ncnn_model" || {
    echo "Missing model: $ROOT/model/yolo11n_${MODEL_SIZE}_ncnn_model" >&2
    exit 1
}
WEIGHTS="$ROOT/model/trash-detection-yolo11n.pt"
WEIGHTS_SHA256=13554af414247d33db7d56551e1afb2cb7d0ac5462de5d66df96a81a02fe648d
if ! test -f "$WEIGHTS"; then
    temp_weights=$(mktemp "$ROOT/model/.trash-detection-yolo11n.XXXXXX")
    trap 'rm -f -- "$temp_weights"' EXIT
    curl --fail --location --retry 3 \
        "https://huggingface.co/Alope/trash-detection-yolo11n/resolve/56c9ddb4208db64ba54bc27359cc2f19986eb803/best.pt" \
        --output "$temp_weights"
    if ! echo "$WEIGHTS_SHA256  $temp_weights" | sha256sum --check --status; then
        echo "Downloaded roadside detector checksum mismatch" >&2
        exit 1
    fi
    mv -- "$temp_weights" "$WEIGHTS"
    trap - EXIT
fi
if ! echo "$WEIGHTS_SHA256  $WEIGHTS" | sha256sum --check --status; then
    echo "Roadside detector checksum mismatch: $WEIGHTS" >&2
    exit 1
fi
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
