# Roadside AI V1.0
Copy these files into your existing ~/roadside-ai directory (not a new nested directory). Existing virtualenv and NCNN models are required. Stop ai_benchmark.py first.

    cd ~/roadside-ai
    source .venv/bin/activate
    python roadside_ai.py

Run for at least 4 minutes, then Ctrl+C. Check data/videos, data/detections and data/metadata. AVI/MJPEG is chosen for simple local recording without an H.264 encoder dependency; files can be large. The recording loop samples the latest frame at 30 FPS, repeating frames if necessary; under load actual recording throughput can be lower and playback duration may differ from wall time. All timestamps are UTC. Incomplete .partial.avi files after power loss may require recovery and are not automatically deleted. Storage cleanup deletes oldest completed videos or detection groups when data exceeds 40 decimal GB or free disk falls below 5 decimal GB. Back up important files. No GPS or network. The COCO model is not trained specifically for litter. Two-second image sampling may omit short events; continuous video is retained for review.

After manual testing:

    bash install_service.sh
    sudo systemctl status roadside-ai
    journalctl -u roadside-ai -f

Stop service before manual camera tests: sudo systemctl stop roadside-ai
Restart: sudo systemctl start roadside-ai
Disable autostart: sudo systemctl disable --now roadside-ai
Shutdown safely: sudo poweroff

The application has not been tested on your Pi. Verify combined FPS, video playback, disk usage and temperature before field use.
