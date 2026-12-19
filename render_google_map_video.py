#!/usr/bin/env python3
"""Render saved roadside pictures, with a map when GPS fixes are available."""

import argparse
import csv
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import cv2
import numpy as np
from roadside_time import parse_est

ROOT = Path(__file__).resolve().parent
ZOOM = 16
SIZE = 340
MAP_X, MAP_Y = 920, 135
MAP_RECENTER_DISTANCE = 110


def load_key():
    env_file = ROOT / ".env"
    if not env_file.is_file():
        raise SystemExit("Create .env next to this script with GOOGLE_MAPS_API_KEY=your_key.")
    key = ""
    for line in env_file.read_text(encoding="utf-8-sig").splitlines():
        name, separator, value = line.strip().removeprefix("export ").partition("=")
        if separator and name.strip() == "GOOGLE_MAPS_API_KEY":
            key = value.strip().strip("'\042")
    if not key or not all(char.isascii() and (char.isalnum() or char in "_-") for char in key):
        raise SystemExit("Set a valid GOOGLE_MAPS_API_KEY in .env.")
    return key


def capture_time(row):
    for column in ("capture_time_est", "capture_time_utc"):
        value = row.get(column)
        if value and value.strip():
            try:
                return parse_est(value.strip())
            except ValueError:
                continue
    raise ValueError("missing or invalid capture timestamp")


def read_records(batch_folders):
    rows = []
    for batch_folder in batch_folders:
        csv_path = batch_folder / "live_detections.csv"
        if not csv_path.is_file():
            raise SystemExit(f"Missing detection CSV: {csv_path}")
        with csv_path.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            for row in reader:
                if None in row or any(
                    "\x00" in value for value in row.values() if isinstance(value, str)
                ):
                    print(f"Skipping corrupt CSV record at {csv_path}:{reader.line_num}.",
                          file=sys.stderr)
                    continue
                try:
                    capture_time(row)
                except ValueError as error:
                    print(f"Skipping {csv_path}:{reader.line_num}: {error}.",
                          file=sys.stderr)
                    continue
                if not row.get("picture") or not row["picture"].strip():
                    print(f"Skipping {csv_path}:{reader.line_num}: missing picture filename.",
                          file=sys.stderr)
                    continue
                row["_batch_folder"] = str(batch_folder)
                rows.append(row)
    if not rows:
        raise SystemExit("No picture records found in the selected folders.")
    return sorted(rows, key=capture_time)


def check_photos(rows):
    usable = []
    for row in rows:
        photo_path = Path(row["_batch_folder"]) / row["picture"]
        if not photo_path.is_file():
            raise SystemExit(f"Missing photo: {photo_path}")
        if photo_path.stat().st_size == 0:
            print(f"Skipping empty photo: {photo_path}", file=sys.stderr)
            continue
        if cv2.imread(str(photo_path)) is None:
            print(f"Skipping unreadable photo: {photo_path}", file=sys.stderr)
            continue
        usable.append(row)
    if not usable:
        raise SystemExit("No readable picture files found in the selected folders.")
    return usable


def gps_point(row):
    if row["latitude"].strip() and row["longitude"].strip():
        return float(row["latitude"]), float(row["longitude"])
    return None


def fetch_map(center, key):
    query = urlencode({
        "center": f"{center[0]:.8f},{center[1]:.8f}",
        "zoom": ZOOM, "size": f"{SIZE}x{SIZE}",
        "maptype": "roadmap", "format": "png", "key": key,
    })
    try:
        with urlopen("https://maps.googleapis.com/maps/api/staticmap?" + query,
                     timeout=20) as response:
            if response.headers.get("X-Staticmap-API-Warning"):
                raise SystemExit("Google Maps returned an API warning. Check your key configuration.")
            payload = response.read()
    except HTTPError as error:
        raise SystemExit(f"Google Maps HTTP {error.code}. Check API enablement, billing and key restrictions.") from None
    except (URLError, TimeoutError):
        raise SystemExit("Could not reach Google Maps. Check the Pi's internet connection.") from None
    image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (SIZE, SIZE):
        raise SystemExit("Google Maps did not return the expected image.")
    return image


def world_pixel(point):
    latitude, longitude = point
    scale = 256 * 2 ** ZOOM
    return (
        scale * (longitude + 180) / 360,
        scale * (0.5 - math.asinh(math.tan(math.radians(latitude))) / (2 * math.pi)),
    )


def label(canvas, value, x, y, size=0.56, color=(230, 235, 240)):
    cv2.putText(canvas, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                size, color, 1, cv2.LINE_AA)


def render_frames(rows, street_map, center, directory, map_provider=None):
    track = []
    last_fix = None

    for index, row in enumerate(rows):
        photo_path = Path(row["_batch_folder"]) / row["picture"]
        photo = cv2.imread(str(photo_path))
        if photo is None:
            raise SystemExit(f"Could not read {photo_path}.")
        canvas = np.full((600, 1280, 3), (24, 27, 32), dtype=np.uint8)
        height, width = photo.shape[:2]
        ratio = min(870 / width, 530 / height)
        photo = cv2.resize(photo, (round(width * ratio), round(height * ratio)),
                           interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR)
        height, width = photo.shape[:2]
        left, top = (900 - width) // 2, (550 - height) // 2
        canvas[top:top + height, left:left + width] = photo

        fix = gps_point(row)
        color = (0, 200, 255)
        status = "GPS unavailable" if center is None else "Waiting for first GPS fix"
        if fix is not None:
            last_fix = fix
            x, y = world_pixel(fix)
            track.append((x, y))
            if map_provider is not None and center is not None:
                center_x, center_y = world_pixel(center)
                if max(abs(x - center_x), abs(y - center_y)) > MAP_RECENTER_DISTANCE:
                    street_map = map_provider(fix)
                    center = fix
            status, color = "GPS matched", (100, 230, 145)
        elif last_fix is not None:
            status = "Last known location"

        if street_map is not None:
            center_x, center_y = world_pixel(center)
            inset = canvas[MAP_Y:MAP_Y + SIZE, MAP_X:MAP_X + SIZE]
            inset[:] = street_map
            # Reserve the bottom edge for the supplied map attribution.
            overlay = inset[:-32].copy()
            points = [(round(SIZE / 2 + x - center_x),
                       round(SIZE / 2 + y - center_y)) for x, y in track]
            if len(points) > 1:
                cv2.polylines(overlay, [np.asarray(points, dtype=np.int32)], False,
                              (45, 120, 40), 2, cv2.LINE_AA)
            if points:
                cv2.circle(overlay, points[-1], 8, (30, 35, 40), -1, cv2.LINE_AA)
                cv2.circle(overlay, points[-1], 6, color, -1, cv2.LINE_AA)
            inset[:-32] = overlay

        label(canvas, "Vehicle location", MAP_X, 55, 0.85)
        label(canvas, "iPhone GPS fixes", MAP_X, 85)
        label(canvas, status, MAP_X, 515, color=color)
        if last_fix is not None:
            label(canvas, f"{last_fix[0]:.6f}, {last_fix[1]:.6f}", MAP_X, 545)
        timestamp = capture_time(row).strftime("%Y-%m-%d %H:%M:%S EST")
        label(canvas, f"{timestamp}   |   Photo {index + 1}/{len(rows)}", 20, 578)
        if not cv2.imwrite(str(directory / f"{index:04d}.png"), canvas):
            raise SystemExit(f"Could not write frame {index + 1}.")


def main():
    parser = argparse.ArgumentParser(
        description="Create a video from pictures in one or more save batches."
    )
    parser.add_argument(
        "--batch-folder",
        type=Path,
        action="append",
        required=True,
        help="Batch folder containing live_detections.csv and its pictures; repeat to combine folders (the last names the video).",
    )
    parser.add_argument(
        "--output-folder",
        type=Path,
        help="Folder for the generated video (defaults to the first selected batch); an existing video is overwritten.",
    )
    args = parser.parse_args()
    batch_folders = [folder.expanduser().resolve() for folder in args.batch_folder]
    for batch_folder in batch_folders:
        if not batch_folder.is_dir():
            raise SystemExit(f"Batch folder does not exist: {batch_folder}")
    output_folder = (
        args.output_folder.expanduser().resolve()
        if args.output_folder
        else batch_folders[0]
    )
    if not output_folder.is_dir():
        raise SystemExit(f"Output folder does not exist: {output_folder}")
    output = output_folder / f"{batch_folders[-1].name}.mp4"

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("Install FFmpeg with: sudo apt install ffmpeg")

    rows = check_photos(read_records(batch_folders))
    fixes = [point for row in rows if (point := gps_point(row)) is not None]
    center = None
    street_map = None
    map_provider = None
    if fixes:
        center = fixes[0]
        key = load_key()

        def map_provider(point):
            return fetch_map(point, key)

        street_map = map_provider(center)

    with tempfile.TemporaryDirectory(prefix="roadside-map-", dir=output_folder) as temp:
        directory = Path(temp)
        render_frames(rows, street_map, center, directory, map_provider)
        video = directory / "render.mp4"
        subprocess.run([
            ffmpeg, "-hide_banner", "-loglevel", "error",
            "-framerate", "1", "-i", str(directory / "%04d.png"),
            "-vf", "fps=30", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(video),
        ], check=True)
        video.replace(output)

    print(
        f"Created {output} from {len(rows)} photos across "
        f"{len(batch_folders)} batch folders and {len(fixes)} GPS fixes."
    )


if __name__ == "__main__":
    main()
