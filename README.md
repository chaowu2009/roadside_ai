# Roadside AI

The mobile-preview service captures camera frames, detects objects with the
local YOLO11n model, and streams an annotated live view. It can receive iPhone
GPS fixes over TCP. It does **not** record continuous video; detections are
saved as pictures and CSV entries instead.

## Setup and startup

Create or use the existing `.venv` and install the Python dependencies:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Place the NCNN model selected by `image_size` in `config.yaml` at
`model/yolo11n_<image_size>_ncnn_model/`. Configure the camera, image size,
confidence and save interval in `config.yaml`. Stop any other program using the
camera before starting.

The installer downloads the [YOLO11n trash detector](https://huggingface.co/Alope/trash-detection-yolo11n)
once to `model/trash-detection-yolo11n.pt` and checks its SHA-256 hash. Later
starts use the local file. The model is listed as AGPL-3.0; check its model
card and dataset terms before use. Only load a `.pt` checkpoint you trust:
PyTorch loads serialized model objects that can execute code.

```bash
cd ~/roadside-ai
bash install_service.sh
sudo systemctl status roadside-ai
journalctl -u roadside-ai -f
```

The installer replaces the previous `roadside-ai` service definition, enables
it at boot and restarts it. To stop or restart it:

```bash
sudo systemctl stop roadside-ai
sudo systemctl restart roadside-ai
```

To disable automatic startup: `sudo systemctl disable --now roadside-ai`.
For a manual run, stop the service first and run
`.venv/bin/python -u run_with_server.py`. Press Ctrl+C to stop.

## View the live preview on iPhone

1. Connect the iPhone and Raspberry Pi to the same Wi-Fi network.
2. On the Pi, run `hostname -I` to find its local IP address.
3. Open Safari on the iPhone and enter `http://<pi-ip-address>:8081/`.
   For example, if the Pi's address is `192.168.68.81`, open
   `http://192.168.68.81:8081/`.

The live preview includes detection labels and GPS status. Saving is off by
default, with **Stop** highlighted. Tap **Start** to save detected-object
images and CSV entries; tap **Stop** to stop saving. The highlighted button
shows the current state and the active batch folder. Every new Start after
Stop creates a new `detections/batch_YYYY_MM_DD_HH_MM_SS` folder; that session's
images and CSV are saved together there. Detections before you tap **Start**
are not saved.
The detector selector defaults to **General Object Detection**. Choose
**Roadside Detection** to load the roadside checkpoint; switching models may
take a few seconds.
If the page does not open, check the service with
`sudo systemctl status roadside-ai`, confirm both devices are on the same
network, and verify the Pi's current IP address.

## iPhone GPS

For GPS, configure an iPhone app to send NMEA RMC sentences over TCP to the Pi
on port `11123`. GPS is optional; the service saves detections without it.
Only fixes within two seconds of the frame time are matched.

**Security:** The preview and GPS listeners bind to all interfaces and have no
authentication or encryption. Use only on a trusted network; do not expose
these ports to the internet.

## Output and limitations

Each run of the standalone `roadside_ai.py` recorder creates a
`data/batch_YYYY_MM_DD_HH_MM_SS` folder for its video segments, original and
annotated pictures, and metadata. The live demo and benchmark tools also create
a new batch folder for their generated pictures.

To render a video from saved pictures, explicitly select one or more batch
folders. The video is saved in the first selected folder by default; use
`--output-folder` to choose another existing folder. The MP4 is saved directly
in that output folder and named after the last selected batch folder (for
example, `batch_2026_12_15_21_00_00.mp4` below). An existing video is
overwritten only after the new video renders successfully. When GPS fixes are
available, the video includes a map and requires a Google Maps API key in
`.env`. Without GPS fixes, the video is created without a map or API key.
The map follows the vehicle and requests a new map when it moves away from
the current center; a longer route may make more Google Maps API requests.
Corrupt CSV records and empty or unreadable picture files are skipped with
warnings; missing picture files still stop rendering:

```bash
.venv/bin/python render_google_map_video.py \
  --batch-folder detections/batch_2026_12_15_20_00_00 \
  --batch-folder detections/batch_2026_12_15_21_00_00 \
  --output-folder detections/batch_2026_12_15_20_00_00
```

All displayed and saved timestamps use fixed EST (UTC-05:00), including batch
folder names, media filenames, CSV, and metadata. UTC is used internally to
match camera frames with GPS fixes. Matched GPS coordinates are included when
available. Files are not automatically deleted; monitor disk usage and back up
anything important.

General Object Detection uses a COCO model and is not trained specifically
for litter. Roadside Detection uses the separate YOLO11n trash checkpoint.
Short events can be missed between saved images, and camera and
AI throughput depend on hardware. Check the preview and logs before field use.
