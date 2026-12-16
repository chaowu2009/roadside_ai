
import cv2
import time
import threading
from pathlib import Path
from ultralytics import YOLO
from roadside_time import create_batch_directory, est_now

# Configuration
ROOT = Path(__file__).resolve().parent
CAMERA = "/dev/video0"
WIDTH = 1280
HEIGHT = 800
CAMERA_FPS = 100

IMAGE_SIZE=320
MODEL = ROOT / "model" / f"yolo11n_{IMAGE_SIZE}_ncnn_model"
IMAGE_SIZE = 320
CONFIDENCE = 0.4
SAVE_INTERVAL = 2.0

OUTPUT = create_batch_directory(ROOT / "detections")

# Load AI model
print("Loading YOLO NCNN model...")
model = YOLO(str(MODEL), task="detect")

# Initialize camera
cap = cv2.VideoCapture(CAMERA, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)

if not cap.isOpened():
    raise RuntimeError("Cannot open camera")

latest_frame = None
frame_id = 0
running = True
capture_count = 0
lock = threading.Lock()

# Independent camera capture thread
def capture_loop():
    global latest_frame, frame_id, capture_count, running

    while running:
        ret, frame = cap.read()

        if not ret:
            print("Camera capture failed")
            running = False
            break

        with lock:
            latest_frame = frame
            frame_id += 1
            capture_count += 1

thread = threading.Thread(
    target=capture_loop,
    daemon=True
)
thread.start()

print("Camera started.")
print("AI inference started.")
print("Press Ctrl+C to stop.")

start = time.monotonic()
inference_count = 0
object_count = 0
last_saved = 0
last_frame_id = -1
previous_capture_count = 0

try:
    while running:

        with lock:
            if latest_frame is not None and frame_id != last_frame_id:
                frame = latest_frame.copy()
                last_frame_id = frame_id
            else:
                frame = None

        if frame is None:
            time.sleep(0.001)
            continue

        results = model.predict(
            frame,
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            device="cpu",
            verbose=False
        )

        inference_count += 1
        result = results[0]
        detected = len(result.boxes)
        object_count += detected

        now = time.monotonic()

        # Save detected objects locally
        if detected > 0 and now - last_saved >= SAVE_INTERVAL:

            timestamp = est_now().strftime("%Y%m%d_%H%M%S_%fEST")

            filename = OUTPUT / f"{timestamp}.jpg"
            annotated = result.plot()

            if cv2.imwrite(str(filename), annotated):
                last_saved = now

                labels = [
                    model.names[int(c)]
                    for c in result.boxes.cls.tolist()
                ]

                print(f"Detected: {labels}")
                print(f"Saved: {filename}")

        # Report performance every five seconds
        elapsed = now - start

        if elapsed >= 5:

            with lock:
                current_capture_count = capture_count

            camera_fps = (
                current_capture_count - previous_capture_count
            ) / elapsed

            ai_fps = inference_count / elapsed

            print(
                f"Camera: {camera_fps:.1f} FPS | "
                f"AI: {ai_fps:.2f} FPS | "
                f"Inference: {result.speed['inference']:.1f} ms | "
                f"Objects: {object_count}"
            )

            previous_capture_count = current_capture_count
            inference_count = 0
            object_count = 0
            start = now

except KeyboardInterrupt:
    print("\nStopping benchmark...")

finally:
    running = False
    thread.join()
    cap.release()
    print("Benchmark completed.")
