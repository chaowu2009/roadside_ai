#!/usr/bin/env python3
"""Run the roadside AI demo and receive iPhone GPS over TCP."""

import csv
import json
import logging
import signal
import socket
import sys
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from threading import Condition, Event, Lock, Thread

import cv2
import yaml
from ultralytics import YOLO
from roadside_time import EST, create_batch_directory, est_time_tuple, to_est

ROOT = Path(__file__).resolve().parent
GPS_PORT = 11123
PREVIEW_PORT = 8081
MAX_GPS_TIME_DIFFERENCE = 2.0
OBJECT_DETECTOR = "object"
ROADSIDE_DETECTOR = "roadside"
logging.Formatter.converter = staticmethod(est_time_tuple)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S EST",
)


class LatestFrame:
    """Keep only the newest frame so slow consumers skip older frames."""

    def __init__(self):
        self.condition = Condition()
        self.sequence = 0
        self.value = None

    def publish(self, value):
        with self.condition:
            self.sequence += 1
            self.value = value
            self.condition.notify_all()

    def wait_for_next(self, previous_sequence, stop):
        with self.condition:
            self.condition.wait_for(
                lambda: self.sequence != previous_sequence or stop.is_set(),
                timeout=1,
            )
            if stop.is_set() or self.sequence == previous_sequence:
                return previous_sequence, None
            return self.sequence, self.value


def decimal_degrees(value, hemisphere):
    degrees, minutes = divmod(float(value), 100)
    sign = -1 if hemisphere in ("S", "W") else 1
    return sign * (degrees + minutes / 60)


class GPSReceiver:
    def __init__(self):
        self.lock = Lock()
        self.fix = None

    def set_fix(self, fix):
        with self.lock:
            self.fix = fix

    def parse_sentence(self, line):
        fields = line.strip().split("*", 1)[0].split(",")
        if len(fields) < 10 or not fields[0].endswith("RMC"):
            return
        if fields[2] != "A":
            self.set_fix(None)
            return

        try:
            clock = fields[1]
            fmt = "%d%m%y%H%M%S.%f" if "." in clock else "%d%m%y%H%M%S"
            fix_time = datetime.strptime(fields[9] + clock, fmt).replace(
                tzinfo=timezone.utc
            )
            latitude = decimal_degrees(fields[3], fields[4])
            longitude = decimal_degrees(fields[5], fields[6])
        except ValueError:
            return

        self.set_fix((fix_time, latitude, longitude))

    def receive(self, listener, stop):
        listener.settimeout(1)
        while not stop.is_set():
            try:
                connection, address = listener.accept()
            except TimeoutError:
                continue

            print(f"iPhone GPS connected from {address[0]}")
            try:
                with connection:
                    connection.settimeout(5)
                    with connection.makefile(
                        "r", encoding="ascii", errors="replace"
                    ) as stream:
                        for line in stream:
                            if stop.is_set():
                                return
                            self.parse_sentence(line)
            except OSError as error:
                if not stop.is_set():
                    print(f"GPS connection ended: {error}")
            finally:
                self.set_fix(None)

    def match(self, captured_at):
        with self.lock:
            fix = self.fix

        if fix is None:
            return {}

        fix_time, latitude, longitude = fix
        difference = abs((captured_at - fix_time).total_seconds())
        if difference > MAX_GPS_TIME_DIFFERENCE:
            return {}

        return {
            "gps_time_est": to_est(fix_time).isoformat(),
            "latitude": latitude,
            "longitude": longitude,
            "gps_time_difference_s": round(difference, 3),
        }


class RoadsidePrediction:
    def __init__(self, image, names, xyxy, confidence, classes):
        self.image = image
        self.names = names
        self.boxes = SimpleNamespace(xyxy=xyxy, conf=confidence, cls=classes)

    def plot(self):
        annotated = self.image.copy()
        for box, score, class_id in zip(
            self.boxes.xyxy.tolist(),
            self.boxes.conf.tolist(),
            self.boxes.cls.tolist(),
        ):
            x1, y1, x2, y2 = map(int, box)
            label = f"{self.names[int(class_id)]} {score:.2f}"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                annotated, label, (x1, max(15, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2,
            )
        return annotated


class RoadsideDetector:
    def __init__(self, config):
        source = ROOT / "model" / "yolov9"
        weights = ROOT / "model" / "littercam-yolov9c.pt"
        if not source.is_dir():
            raise FileNotFoundError(
                f"YOLOv9 runtime missing: {source}. Run install_service.sh first."
            )
        if not weights.is_file():
            raise FileNotFoundError(f"Roadside detector weights missing: {weights}")
        source_path = str(source.resolve())
        if source_path not in sys.path:
            sys.path.insert(0, source_path)

        import torch
        from utils.augmentations import letterbox
        from utils.general import non_max_suppression, scale_boxes

        self.torch = torch
        self.letterbox = letterbox
        self.non_max_suppression = non_max_suppression
        self.scale_boxes = scale_boxes
        # This local checkpoint serializes a model object, so only load trusted weights.
        checkpoint = torch.load(
            str(weights), map_location="cpu", weights_only=False
        )
        self.device = torch.device("cpu")
        self.model = (
            checkpoint.get("ema") or checkpoint["model"]
        ).to(self.device).float().eval()
        if isinstance(self.model.names, (list, tuple)):
            self.model.names = dict(enumerate(self.model.names))
        self.stride = max(int(self.model.stride.max()), 32)
        self.names = self.model.names
        self.image_size = int(config["image_size"])
        self.confidence = float(config["confidence"])

    def predict(self, frame, **_):
        image = self.letterbox(
            frame,
            self.image_size,
            stride=self.stride,
            auto=True,
        )[0]
        image = image.transpose((2, 0, 1))[::-1]
        image = self.torch.from_numpy(image.copy()).to(self.device)
        image = image.float() / 255.0
        image = image.unsqueeze(0)
        with self.torch.inference_mode():
            prediction = self.model(image)[0][1]
            detections = self.non_max_suppression(
                prediction,
                self.confidence,
                iou_thres=0.45,
                max_det=300,
            )[0]
            if len(detections):
                detections[:, :4] = self.scale_boxes(
                    image.shape[2:], detections[:, :4], frame.shape
                ).round()
        if len(detections):
            xyxy = detections[:, :4]
            confidence = detections[:, 4]
            classes = detections[:, 5]
        else:
            xyxy = self.torch.empty((0, 4))
            confidence = self.torch.empty((0,))
            classes = self.torch.empty((0,))
        return [RoadsidePrediction(frame, self.names, xyxy, confidence, classes)]


class DetectorController:
    def __init__(self, model, config):
        self._lock = Lock()
        self._model = model
        self._config = config
        self._mode = OBJECT_DETECTOR

    @property
    def mode(self):
        with self._lock:
            return self._mode

    def select(self, mode):
        if mode not in (OBJECT_DETECTOR, ROADSIDE_DETECTOR):
            raise ValueError(f"Unknown detector mode: {mode}")

        with self._lock:
            if mode != self._mode:
                if mode == OBJECT_DETECTOR:
                    model_path = (
                        ROOT / "model"
                        / f"yolo11n_{int(self._config['image_size'])}_ncnn_model"
                    )
                    model = YOLO(str(model_path), task="detect")
                else:
                    model = RoadsideDetector(self._config)
                self._model = model
                self._mode = mode
            return self._mode

    def predict(self, *args, **kwargs):
        with self._lock:
            return self._model.predict(*args, **kwargs)


class SaveBatch:
    def __init__(self, parent):
        self.parent = parent
        self._lock = Lock()
        self._directory = None

    def is_set(self):
        with self._lock:
            return self._directory is not None

    def current_dir(self):
        with self._lock:
            return self._directory

    def set(self):
        with self._lock:
            if self._directory is None:
                self._directory = create_batch_directory(self.parent)
            return self._directory

    def clear(self):
        with self._lock:
            self._directory = None


def capture_frames(camera, frames, stop, failed):
    try:
        while not stop.is_set():
            ok, frame = camera.read()
            if not ok:
                if stop.is_set():
                    return
                logging.error("Camera read failed.")
                failed.set()
                stop.set()
                return
            frames.publish((datetime.now(timezone.utc), frame))
    except Exception:
        logging.exception("Camera capture failed.")
        failed.set()
        stop.set()
    finally:
        camera.release()


def preview_handler(previews, stop, saving, detectors):
    class Preview(BaseHTTPRequestHandler):
        def log_date_time_string(self):
            return datetime.now(EST).strftime("%d/%b/%Y:%H:%M:%S EST")

        def do_GET(self):
            if self.path == "/":
                batch_dir = saving.current_dir()
                is_saving = str(batch_dir is not None).lower()
                is_stopped = str(batch_dir is None).lower()
                start_active = "active" if batch_dir is not None else ""
                stop_active = "active" if batch_dir is None else ""
                batch_name = batch_dir.name if batch_dir is not None else ""
                detector_mode = detectors.mode
                object_active = "active" if detector_mode == OBJECT_DETECTOR else ""
                roadside_active = "active" if detector_mode == ROADSIDE_DETECTOR else ""
                page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Roadside AI Live Preview</title>
  <style>
    button.active {{ background: #167d3f; color: white; }}
  </style>
</head>
<body>
  <main>
    <h1>Roadside AI Live Preview</h1>
    <img src="/stream" alt="Live camera preview" style="max-width: 100%; height: auto">
    <p>
      <button id="start" type="button" class="{start_active}" aria-pressed="{is_saving}">Start</button>
      <button id="stop" type="button" class="{stop_active}" aria-pressed="{is_stopped}">Stop</button>
      <span id="status"></span>
    </p>
    <p>
      Detector:
      <button id="object-detector" type="button" class="{object_active}" aria-pressed="{str(detector_mode == OBJECT_DETECTOR).lower()}">General Object Detection</button>
      <button id="roadside-detector" type="button" class="{roadside_active}" aria-pressed="{str(detector_mode == ROADSIDE_DETECTOR).lower()}">Roadside Detection</button>
      <span id="detector-status"></span>
    </p>
  </main>
  <script>
    let isSaving = {is_saving};
    const stopButton = document.getElementById("stop");
    const button = document.getElementById("start");
    const status = document.getElementById("status");
    let activeBatch = "{batch_name}";
    const objectDetector = document.getElementById("object-detector");
    const roadsideDetector = document.getElementById("roadside-detector");
    const detectorStatus = document.getElementById("detector-status");
    function updateState(saving, batch = activeBatch) {{
      isSaving = saving;
      activeBatch = batch || "";
      button.classList.toggle("active", isSaving);
      stopButton.classList.toggle("active", !isSaving);
      button.setAttribute("aria-pressed", String(isSaving));
      stopButton.setAttribute("aria-pressed", String(!isSaving));
      status.textContent = isSaving
        ? "Saving to detections/" + activeBatch
        : "Not saving";
    }}
    updateState(isSaving);
    async function setSaving(endpoint) {{
      button.disabled = true;
      stopButton.disabled = true;
      try {{
        const response = await fetch(endpoint, {{ method: "POST" }});
        const result = await response.json();
        if (!response.ok) throw new Error(result.error || "Could not update saving state");
        updateState(result.status === "saving", result.batch);
      }} catch (error) {{
        status.textContent = error.message;
      }} finally {{
        button.disabled = false;
        stopButton.disabled = false;
      }}
    }}
    button.addEventListener("click", () => setSaving("/start"));
    stopButton.addEventListener("click", () => setSaving("/stop"));
    function updateDetector(mode) {{
      const isObject = mode === "{OBJECT_DETECTOR}";
      objectDetector.classList.toggle("active", isObject);
      roadsideDetector.classList.toggle("active", !isObject);
      objectDetector.setAttribute("aria-pressed", String(isObject));
      roadsideDetector.setAttribute("aria-pressed", String(!isObject));
      detectorStatus.textContent = isObject
        ? "General object detection"
        : "Roadside detection";
    }}
    async function selectDetector(mode) {{
      objectDetector.disabled = true;
      roadsideDetector.disabled = true;
      detectorStatus.textContent = "Loading detector...";
      try {{
        const response = await fetch("/detector", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ mode }})
        }});
        const result = await response.json();
        if (!response.ok) throw new Error(result.error || "Could not load detector");
        updateDetector(result.mode);
      }} catch (error) {{
        detectorStatus.textContent = error.message;
      }} finally {{
        objectDetector.disabled = false;
        roadsideDetector.disabled = false;
      }}
    }}
    updateDetector("{detector_mode}");
    objectDetector.addEventListener("click", () => selectDetector("{OBJECT_DETECTOR}"));
    roadsideDetector.addEventListener("click", () => selectDetector("{ROADSIDE_DETECTOR}"));
  </script>
</body>
</html>"""
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page.encode("utf-8"))))
                self.end_headers()
                self.wfile.write(page.encode("utf-8"))
                return

            if self.path != "/stream":
                self.send_error(404)
                return

            try:
                self.send_response(200)
                self.send_header(
                    "Content-Type", "multipart/x-mixed-replace; boundary=frame"
                )
                self.send_header("Cache-Control", "no-store")
                self.end_headers()

                seen = 0
                while not stop.is_set():
                    seen, jpeg = previews.wait_for_next(seen, stop)
                    if jpeg is None:
                        continue
                    header = (
                        b"--frame\r\nContent-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
                    )
                    self.wfile.write(header + jpeg + b"\r\n")
            except OSError:
                return

        def do_POST(self):
            if self.path == "/start":
                try:
                    batch_dir = saving.set()
                except OSError as exc:
                    self.send_json(500, {"error": f"Could not create save batch: {exc}"})
                    return
                logging.info("Started saving to %s", batch_dir)
                self.send_json(
                    200, {"status": "saving", "batch": batch_dir.name}
                )
                return
            elif self.path == "/stop":
                batch_dir = saving.current_dir()
                saving.clear()
                if batch_dir is not None:
                    logging.info("Stopped saving to %s", batch_dir)
                self.send_json(200, {"status": "stopped"})
                return
            elif self.path == "/detector":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 0 < length <= 1024:
                        raise ValueError("Invalid detector request size")
                    payload = json.loads(self.rfile.read(length))
                    if not isinstance(payload, dict):
                        raise ValueError("Detector request must be a JSON object")
                    mode = detectors.select(payload.get("mode"))
                except (
                    AttributeError,
                    EOFError,
                    ImportError,
                    KeyError,
                    OSError,
                    RuntimeError,
                    TypeError,
                    ValueError,
                ) as exc:
                    self.send_json(400, {"error": str(exc)})
                    return
                self.send_json(200, {"mode": mode})
                return
            else:
                self.send_error(404)
                return

        def send_json(self, status, payload):
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Preview


def draw_summary(image, detections, gps_fields, captured_at):
    height = image.shape[0]
    lines = [
        f"{item['object']}  {item['confidence']:.1%}"
        for item in detections
    ] or ["No objects detected"]
    panel = cv2.copyMakeBorder(
        image, 0, 55 + 25 * len(lines), 0, 0,
        cv2.BORDER_CONSTANT, value=(24, 24, 24),
    )
    gps_status = "GPS matched" if gps_fields else "GPS waiting / stale"
    cv2.putText(
        panel,
        f"{to_est(captured_at).strftime('%Y-%m-%d-%H-%M-%S EST')}  |  "
        f"Detections: {len(detections)}  |  {gps_status}",
        (10, height + 24), cv2.FONT_HERSHEY_SIMPLEX,
        0.58, (120, 240, 160), 1, cv2.LINE_AA,
    )
    for index, line in enumerate(lines):
        cv2.putText(
            panel, line, (10, height + 50 + index * 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 1, cv2.LINE_AA,
        )
    return panel


def run_detection(detectors, config, frames, previews, gps, stop, saving):
    columns = [
        "capture_time_est", "gps_time_est", "latitude", "longitude",
        "gps_time_difference_s", "picture", "objects",
    ]

    image_size = int(config["image_size"])
    confidence = float(config["confidence"])
    save_interval = float(config.get("save_interval", 2.0))
    last_saved = float("-inf")
    seen = 0
    log = None
    writer = None
    active_batch = None

    try:
        while not stop.is_set():
            seen, captured = frames.wait_for_next(seen, stop)
            if captured is None:
                continue
            captured_at, frame = captured
            result = detectors.predict(
                frame, imgsz=image_size, conf=confidence, verbose=False
            )[0]

            detections = []
            if result.boxes is not None:
                detections = [
                    {"object": result.names[int(cls)], "confidence": round(score, 4)}
                    for cls, score in zip(
                        result.boxes.cls.tolist(), result.boxes.conf.tolist()
                    )
                ]
                detections.sort(key=lambda item: item["confidence"], reverse=True)

            annotated = result.plot()
            gps_fields = gps.match(captured_at)
            now = time.monotonic()
            batch_dir = saving.current_dir()
            if batch_dir != active_batch:
                if log is not None:
                    log.close()
                    log = None
                    writer = None
                active_batch = batch_dir
                last_saved = float("-inf")

            if (
                active_batch is not None
                and detections
                and now - last_saved >= save_interval
            ):
                if log is None:
                    log = (active_batch / "live_detections.csv").open(
                        "a", newline="", encoding="utf-8"
                    )
                    writer = csv.DictWriter(log, fieldnames=columns)
                    if log.tell() == 0:
                        writer.writeheader()
                        log.flush()
                filename = (
                    "live_"
                    + to_est(captured_at).strftime("%Y%m%d_%H%M%S_%fEST")
                    + ".jpg"
                )
                if cv2.imwrite(str(active_batch / filename), annotated):
                    writer.writerow({
                        "capture_time_est": to_est(captured_at).isoformat(),
                        "picture": filename,
                        "objects": json.dumps(detections, ensure_ascii=False),
                        **gps_fields,
                    })
                    log.flush()
                    last_saved = now
                    status = "matched" if gps_fields else "missing"
                    print(f"Saved {filename} | GPS {status}")
                else:
                    print(f"Could not save {filename}")

            panel = draw_summary(annotated, detections, gps_fields, captured_at)
            ok, jpeg = cv2.imencode(".jpg", panel, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                previews.publish(jpeg.tobytes())
    finally:
        if log is not None:
            log.close()


def main():
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    image_size = int(config["image_size"])
    model_path = ROOT / "model" / f"yolo11n_{image_size}_ncnn_model"
    if not model_path.is_dir():
        raise SystemExit(f"Model directory not found: {model_path}")
    model = YOLO(str(model_path), task="detect")
    detectors = DetectorController(model, config)

    stop = Event()
    saving = SaveBatch(ROOT / "detections")
    capture_failed = Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    frames = LatestFrame()
    previews = LatestFrame()
    gps = GPSReceiver()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as gps_listener:
        gps_listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        gps_listener.bind(("0.0.0.0", GPS_PORT))
        gps_listener.listen(1)

        with ThreadingHTTPServer(
            ("0.0.0.0", PREVIEW_PORT),
            preview_handler(previews, stop, saving, detectors),
        ) as server:
            camera_device = config.get("camera", "/dev/video0")
            camera = cv2.VideoCapture(camera_device, cv2.CAP_V4L2)
            if not camera.isOpened():
                camera.release()
                raise SystemExit(f"Could not open {camera_device}. Check camera use.")

            camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 800)
            camera.set(cv2.CAP_PROP_FPS, 100)
            print(
                f"Camera negotiated {camera.get(cv2.CAP_PROP_FRAME_WIDTH):.0f} x "
                f"{camera.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f} at "
                f"{camera.get(cv2.CAP_PROP_FPS):.1f} fps"
            )

            capture_thread = Thread(
                target=capture_frames,
                args=(camera, frames, stop, capture_failed),
                daemon=True,
            )
            gps_thread = Thread(
                target=gps.receive, args=(gps_listener, stop), daemon=True
            )
            capture_thread.start()
            gps_thread.start()
            Thread(target=server.serve_forever, daemon=True).start()
            print(f"Live preview on TCP {PREVIEW_PORT} | GPS listener on TCP {GPS_PORT}")
            try:
                run_detection(
                    detectors, config, frames, previews, gps, stop, saving
                )
            except KeyboardInterrupt:
                pass
            finally:
                stop.set()
                server.shutdown()
                capture_thread.join(timeout=3)
                gps_thread.join(timeout=6)
            if capture_failed.is_set():
                raise RuntimeError("Camera capture failed")


if __name__ == "__main__":
    main()
