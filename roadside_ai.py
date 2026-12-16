#!/usr/bin/env python3
import cv2
import yaml
import time
import signal
import threading
import logging
import shutil
import json
from pathlib import Path
from ultralytics import YOLO
from roadside_time import create_batch_directory, est_from_timestamp, est_time_tuple

ROOT = Path(__file__).resolve().parent
C = yaml.safe_load((ROOT / 'config.yaml').read_text())
DATA_ROOT = ROOT / 'data'
DATA = None
logging.Formatter.converter = staticmethod(est_time_tuple)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S EST',
)
stop = threading.Event()
lock = threading.Lock()
latest = None
seq = 0
counts = {'camera': 0, 'ai': 0, 'video': 0}
errors = []
active_video = None

def stamp(t):
    return est_from_timestamp(t).strftime('%Y%m%dT%H%M%S_%fEST')

def shutdown(*_):
    stop.set()

signal.signal(signal.SIGTERM, shutdown)
signal.signal(signal.SIGINT, shutdown)

def worker(fn):
    try:
        fn()
    except Exception as exc:
        logging.exception('Worker failed: %s', fn.__name__)
        errors.append(exc)
        stop.set()

def capture():
    global latest, seq
    cap = cv2.VideoCapture(C['camera'], cv2.CAP_V4L2)
    try:
        if not cap.isOpened():
            raise RuntimeError('Cannot open camera')
        for prop, value in [(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG')), (cv2.CAP_PROP_FRAME_WIDTH,C['width']), (cv2.CAP_PROP_FRAME_HEIGHT,C['height']), (cv2.CAP_PROP_FPS,C['camera_fps']), (cv2.CAP_PROP_BUFFERSIZE,1)]:
            cap.set(prop,value)
        logging.info('Camera negotiated %sx%s at %s FPS',cap.get(3),cap.get(4),cap.get(5))
        last_ok = time.monotonic()
        while not stop.is_set():
            ok, frame = cap.read()
            if not ok:
                if time.monotonic()-last_ok > 5: raise RuntimeError('Camera read failed for 5 seconds')
                stop.wait(.02)
                continue
            last_ok = time.monotonic()
            with lock:
                seq += 1
                latest = (seq, time.time(), frame)
                counts['camera'] += 1
    finally:
        cap.release()

def snapshot():
    with lock:
        return latest

def record():
    global active_video
    writer = None
    path = None
    start = 0
    next_tick = time.monotonic()
    period = 1 / C['record_fps']
    try:
        while not stop.is_set():
            if stop.wait(max(0,next_tick-time.monotonic())): break
            now = time.monotonic()
            next_tick += period
            if next_tick < now: next_tick = now + period
            item = snapshot()
            if item is None: continue
            _, ts, frame = item
            if writer is None or now-start >= C['segment_seconds']:
                if writer is not None:
                    writer.release()
                    path.rename(path.with_name(path.name.replace('.partial.avi','.avi')))
                path = DATA/'videos'/f'{stamp(time.time())}.partial.avi'
                with lock: active_video = path
                h,w = frame.shape[:2]
                writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),C['record_fps'],(w,h))
                if not writer.isOpened(): raise RuntimeError('Cannot open MJPG video writer')
                start = now
                logging.info('Recording %s',path.name)
            writer.write(frame)
            with lock: counts['video'] += 1
    finally:
        if writer is not None:
            writer.release()
            if path.exists(): path.rename(path.with_name(path.name.replace('.partial.avi','.avi')))
        with lock: active_video = None

def detect():
    size = C['image_size']
    model_path = ROOT / 'model' / f'yolo11n_{size}_ncnn_model'
    if not model_path.is_dir(): raise RuntimeError(f'Model missing: {model_path}')
    model = YOLO(str(model_path),task='detect')
    last_id = -1
    last_save = float('-inf')
    while not stop.is_set():
        item = snapshot()
        if item is None or item[0] == last_id:
            stop.wait(.005)
            continue
        last_id, ts, frame = item
        result = model.predict(frame,imgsz=size,conf=C['confidence'],device='cpu',verbose=False)[0]
        with lock: counts['ai'] += 1
        objects = []
        for box in result.boxes:
            label = result.names[int(box.cls.item())]
            if C['classes'] and label not in C['classes']: continue
            objects.append({'class':label,'confidence':float(box.conf.item()),'xyxy':box.xyxy[0].tolist()})
        now = time.monotonic()
        if not objects or now-last_save < C['save_interval']: continue
        key = stamp(ts)
        original = DATA/'detections/original'/f'{key}.jpg'
        annotated = DATA/'detections/annotated'/f'{key}.jpg'
        meta = DATA/'metadata'/f'{key}.json'
        marked = frame.copy()
        for obj in objects:
            x1,y1,x2,y2 = map(int,obj['xyxy'])
            cv2.rectangle(marked,(x1,y1),(x2,y2),(0,255,0),2)
            cv2.putText(marked,f"{obj['class']} {obj['confidence']:.2f}",(x1,max(15,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,255,0),2)
        if not cv2.imwrite(str(original),frame) or not cv2.imwrite(str(annotated),marked): raise RuntimeError('Detection image write failed')
        tmp = meta.with_suffix('.tmp')
        tmp.write_text(json.dumps({'timestamp_est':est_from_timestamp(ts).isoformat(),'frame_id':last_id,'model':model_path.name,'objects':objects,'original':str(original.relative_to(DATA)),'annotated':str(annotated.relative_to(DATA))},indent=2))
        tmp.replace(meta)
        last_save = now
        logging.info('Saved detection %s: %s',key,[o['class'] for o in objects])

def cleanup():
    # Delete oldest completed video or complete detection group first.
    with lock: protected = active_video
    files = [p for p in DATA_ROOT.rglob('*') if p.is_file()]
    total = sum(p.stat().st_size for p in files if p.exists())
    groups = []
    for p in DATA_ROOT.rglob('*.avi'):
        if p != protected and '.partial.' not in p.name: groups.append((p.stat().st_mtime,[p]))
    for metadata_dir in DATA_ROOT.rglob('metadata'):
        for p in metadata_dir.glob('*.json'):
            detection_dir = metadata_dir.parent
            if detection_dir.name != 'detections':
                detection_dir = detection_dir/'detections'
            groups.append((
                p.stat().st_mtime,
                [
                    p,
                    detection_dir/'original'/f'{p.stem}.jpg',
                    detection_dir/'annotated'/f'{p.stem}.jpg',
                ],
            ))
    for _, group in sorted(groups,key=lambda x:x[0]):
        if total <= C['max_data_gb']*1e9 and shutil.disk_usage(DATA_ROOT).free >= C['min_free_gb']*1e9: break
        for p in group:
            if p.exists():
                total -= p.stat().st_size
                p.unlink()
        logging.warning('Storage cleanup: %s',group[0].name)
    if shutil.disk_usage(DATA_ROOT).free < C['min_free_gb']*1e9:
        raise RuntimeError('Insufficient free storage after cleanup')

def main():
    global DATA
    DATA = create_batch_directory(DATA_ROOT)
    for name in ('videos', 'detections/original', 'detections/annotated', 'metadata'):
        (DATA / name).mkdir(parents=True, exist_ok=True)
    cleanup()
    threads = [threading.Thread(target=worker,args=(fn,),name=fn.__name__,daemon=True) for fn in (capture,record,detect)]
    for t in threads: t.start()
    previous = time.monotonic()
    old = dict(counts)
    last_cleanup = previous
    try:
        while not stop.wait(5):
            now = time.monotonic()
            with lock: current = dict(counts)
            rates = {k:(current[k]-old[k])/(now-previous) for k in current}
            logging.info('Camera %.1f FPS | AI %.1f FPS | Video %.1f FPS',rates['camera'],rates['ai'],rates['video'])
            old,previous = current,now
            if now-last_cleanup >= 30:
                cleanup()
                last_cleanup = now
    finally:
        stop.set()
        for t in threads: t.join(timeout=10)
        if any(t.is_alive() for t in threads): errors.append(RuntimeError('Worker shutdown timeout'))
    return 1 if errors else 0

if __name__ == '__main__':
    raise SystemExit(main())
