#!/usr/bin/env python3
"""Standalone local OpenCV demo. Stop roadside-ai before opening the camera."""
import time
from pathlib import Path
import cv2
import yaml
from ultralytics import YOLO
from roadside_time import create_batch_directory, est_now

ROOT = Path(__file__).resolve().parent
OUTPUT = create_batch_directory(ROOT / "data")
C = yaml.safe_load((ROOT / 'config.yaml').read_text())
size = int(C['image_size'])
model = YOLO(str(ROOT / 'model' / f'yolo11n_{size}_ncnn_model'), task='detect')
window = 'Roadside AI | Live Demo'
cap = cv2.VideoCapture(C['camera'], cv2.CAP_V4L2)
try:
    if not cap.isOpened():
        raise RuntimeError('Cannot open camera. Stop roadside-ai service first.')
    for prop, value in [(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG')),
                        (cv2.CAP_PROP_FRAME_WIDTH, C['width']),
                        (cv2.CAP_PROP_FRAME_HEIGHT, C['height']),
                        (cv2.CAP_PROP_FPS, C['camera_fps']),
                        (cv2.CAP_PROP_BUFFERSIZE, 1)]:
        cap.set(prop, value)
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 1200, 760)
    cv2.createTrackbar('Confidence %', window, max(1, min(100, round(C['confidence']*100))), 100, lambda _: None)
    fps = 0.0
    previous = time.monotonic()
    while True:
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError('Camera read failed')
        conf = max(1, cv2.getTrackbarPos('Confidence %', window))/100
        start = time.monotonic()
        result = model.predict(frame, imgsz=size, conf=conf, verbose=False)[0]
        latency = (time.monotonic()-start)*1000
        annotated = result.plot()
        now = time.monotonic()
        rate = 1/max(now-previous, 1e-6)
        fps = rate if not fps else .9*fps+.1*rate
        previous = now
        h,w = annotated.shape[:2]
        panel = cv2.copyMakeBorder(annotated, 76, 42, 0, 340, cv2.BORDER_CONSTANT, value=(25,25,25))
        def text(s,x,y,scale=.65,color=(235,235,235)):
            cv2.putText(panel,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
        text('ROADSIDE AI | LIVE DEMO',18,30,.85,(100,240,160))
        text(f'{w}x{h} | YOLO11n {size} | {fps:.1f} FPS | {latency:.0f} ms',18,60)
        boxes = result.boxes
        text(f'Detected objects: {len(boxes)}',w+15,110,.65,(100,240,160))
        rows = sorted(zip(boxes.cls.tolist(),boxes.conf.tolist()),key=lambda x:-x[1])
        limit = max(0,(h-65)//30)
        for i,(cls,score) in enumerate(rows[:limit]):
            text(f'{result.names[int(cls)]}: {score:.0%}',w+15,150+i*30)
        if len(rows)>limit: text(f'+ {len(rows)-limit} more',w+15,150+limit*30)
        if not rows: text('No objects detected',w+15,150)
        text('S: Save picture   Q / Esc: Quit',18,h+103)
        cv2.imshow(window,panel)
        key = cv2.waitKey(1)&0xff
        if key in (ord('q'),27): break
        if key == ord('s'):
            stamp = est_now().strftime('%Y%m%d_%H%M%S_%fEST')
            for suffix,img in [('original',frame),('annotated',annotated),('dashboard',panel)]:
                path = OUTPUT/f'{stamp}_{suffix}.jpg'
                if not cv2.imwrite(str(path),img): print(f'Failed to save {path}')
                else: print(f'Saved {path}')
        if cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1: break
finally:
    cap.release()
    cv2.destroyAllWindows()
