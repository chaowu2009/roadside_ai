
import cv2
import time

cap = cv2.VideoCapture("/dev/video0", cv2.CAP_V4L2)

cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 800)
cap.set(cv2.CAP_PROP_FPS, 100)

if not cap.isOpened():
    raise RuntimeError("Cannot open camera")

print("Width:", cap.get(cv2.CAP_PROP_FRAME_WIDTH))
print("Height:", cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print("Configured FPS:", cap.get(cv2.CAP_PROP_FPS))

start = time.monotonic()
count = 0

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            print("Failed to capture frame")
            break

        count += 1
        elapsed = time.monotonic() - start

        if elapsed >= 5:
            print(f"Actual FPS: {count / elapsed:.2f}")
            start = time.monotonic()
            count = 0

        cv2.imshow("Roadside AI Camera", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    cap.release()
    cv2.destroyAllWindows()
