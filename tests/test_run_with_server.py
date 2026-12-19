import csv
import json
import unittest
from datetime import datetime, timedelta, timezone
from http.server import ThreadingHTTPServer
from io import StringIO
from pathlib import Path
from subprocess import CalledProcessError
from tempfile import TemporaryDirectory
from threading import Event, Thread
from urllib.request import Request, urlopen
from unittest.mock import Mock, patch

import cv2
import numpy as np

import render_google_map_video
from render_google_map_video import read_records
from run_with_server import (
    DetectorController,
    GPSReceiver,
    LatestFrame,
    SaveBatch,
    capture_frames,
    draw_summary,
    preview_handler,
    run_detection,
)
from roadside_time import EST, create_batch_directory, parse_est


class ESTTimeTests(unittest.TestCase):
    def test_utc_timestamp_converts_to_fixed_est(self):
        value = parse_est("2026-12-15T00:00:00+00:00")
        self.assertEqual(value.isoformat(), "2026-12-14T19:00:00-05:00")

    def test_naive_timestamp_is_interpreted_as_est(self):
        value = parse_est("2026-12-14T19:00:00")
        self.assertEqual(value.tzinfo, EST)


class BatchFolderTests(unittest.TestCase):
    def test_batch_names_use_est_and_avoid_same_second_collisions(self):
        with TemporaryDirectory() as temp_dir:
            batch_time = datetime(2026, 12, 15, 20, 2, 15, tzinfo=EST)
            with patch("roadside_time.est_now", return_value=batch_time):
                first = create_batch_directory(Path(temp_dir))
                second = create_batch_directory(Path(temp_dir))

            self.assertEqual(first.name, "batch_2026_12_15_20_02_15")
            self.assertEqual(second.name, "batch_2026_12_15_20_02_15_02")

    def test_video_records_can_be_combined_from_multiple_batches(self):
        with TemporaryDirectory() as temp_dir:
            batch_a = Path(temp_dir) / "batch_a"
            batch_b = Path(temp_dir) / "batch_b"
            batch_a.mkdir()
            batch_b.mkdir()
            for folder, columns, row in (
                (
                    batch_a,
                    ["capture_time_est", "picture", "latitude", "longitude"],
                    ["2026-12-15T12:01:00-05:00", "later.jpg", "", ""],
                ),
                (
                    batch_b,
                    ["capture_time_utc", "picture", "latitude", "longitude"],
                    ["2026-12-15T17:00:00+00:00", "earlier.jpg", "", ""],
                ),
            ):
                with (folder / "live_detections.csv").open(
                    "w", newline="", encoding="utf-8"
                ) as file:
                    writer = csv.writer(file)
                    writer.writerow(columns)
                    writer.writerow(row)

            rows = read_records([batch_a, batch_b])

            self.assertEqual([row["picture"] for row in rows], [
                "earlier.jpg", "later.jpg"
            ])
            self.assertEqual(rows[0]["_batch_folder"], str(batch_b))

    def test_corrupt_csv_records_are_skipped_without_losing_valid_rows(self):
        with TemporaryDirectory() as temp_dir:
            batch = Path(temp_dir)
            csv_path = batch / "live_detections.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(["capture_time_est", "capture_time_utc", "picture"])
                writer.writerow(["2026-12-15T12:01:00-05:00", "", "later.jpg"])
                writer.writerow(["\x00" * 200])
                writer.writerow(["not-a-timestamp", "", "invalid.jpg"])
                writer.writerow(["2026-12-15T12:02:00-05:00", "", ""])
                writer.writerow(["", "2026-12-15T17:00:00+00:00", "earlier.jpg"])
                writer.writerow(["bad-est", "2026-12-15T17:00:30Z", "fallback.jpg"])
                writer.writerow(["2026-12-15T12:03:00-05:00", "", "last.jpg"])

            with patch("sys.stderr", new_callable=StringIO) as stderr:
                rows = read_records([batch])

            self.assertEqual([row["picture"] for row in rows], [
                "earlier.jpg", "fallback.jpg", "later.jpg", "last.jpg",
            ])
            self.assertIn(f"Skipping corrupt CSV record at {csv_path}:3", stderr.getvalue())
            self.assertIn("missing or invalid capture timestamp", stderr.getvalue())
            self.assertIn("missing picture filename", stderr.getvalue())
            self.assertNotIn("\x00", stderr.getvalue())

    def test_no_valid_csv_records_still_fails(self):
        with TemporaryDirectory() as temp_dir:
            batch = Path(temp_dir)
            with (batch / "live_detections.csv").open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["capture_time_est", "picture"])
                writer.writerow(["\x00" * 20])

            with patch("sys.stderr", new_callable=StringIO):
                with self.assertRaisesRegex(SystemExit, "No picture records found"):
                    read_records([batch])

    def test_empty_photos_are_skipped_but_missing_photos_still_fail(self):
        with TemporaryDirectory() as temp_dir:
            batch = Path(temp_dir)
            self.assertTrue(cv2.imwrite(
                str(batch / "valid.jpg"), np.zeros((20, 20, 3), dtype=np.uint8)
            ))
            (batch / "empty.jpg").touch()
            (batch / "unreadable.jpg").write_bytes(b"\x00" * 200)
            rows = [
                {"_batch_folder": str(batch), "picture": "empty.jpg"},
                {"_batch_folder": str(batch), "picture": "unreadable.jpg"},
                {"_batch_folder": str(batch), "picture": "valid.jpg"},
            ]

            with patch("sys.stderr", new_callable=StringIO) as stderr:
                self.assertEqual(render_google_map_video.check_photos(rows), [rows[2]])
            self.assertIn(f"Skipping empty photo: {batch / 'empty.jpg'}", stderr.getvalue())
            self.assertIn(f"Skipping unreadable photo: {batch / 'unreadable.jpg'}", stderr.getvalue())
            with patch("sys.stderr", new_callable=StringIO):
                with self.assertRaisesRegex(SystemExit, "No readable picture files"):
                    render_google_map_video.check_photos([rows[0]])
            with self.assertRaisesRegex(SystemExit, "Missing photo"):
                render_google_map_video.check_photos([
                    {"_batch_folder": str(batch), "picture": "missing.jpg"},
                ])


class VideoRenderingTests(unittest.TestCase):
    def render_batch(self, temp_dir, gps_values):
        batch = Path(temp_dir) / "batch"
        batch.mkdir()
        with (batch / "live_detections.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["capture_time_est", "picture", "latitude", "longitude"])
            for index, (latitude, longitude) in enumerate(gps_values):
                name = f"{index}.jpg"
                self.assertTrue(cv2.imwrite(str(batch / name), np.zeros((20, 20, 3), dtype=np.uint8)))
                writer.writerow([f"2026-12-15T12:00:0{index}-05:00", name, latitude, longitude])

        def encode(command, check):
            self.assertTrue(check)
            self.assertEqual(len(list(Path(command[-1]).parent.glob("*.png"))), len(gps_values))
            Path(command[-1]).write_bytes(b"video")

        with (
            patch("sys.argv", ["render_google_map_video.py", "--batch-folder", str(batch)]),
            patch("render_google_map_video.shutil.which", return_value="ffmpeg"),
            patch("render_google_map_video.subprocess.run", side_effect=encode),
            patch("render_google_map_video.load_key", return_value="key") as load_key,
            patch("render_google_map_video.fetch_map", return_value=np.zeros((340, 340, 3), dtype=np.uint8)) as fetch_map,
            patch("render_google_map_video.label", wraps=render_google_map_video.label) as label,
        ):
            render_google_map_video.main()

        self.assertTrue((batch / "batch.mp4").is_file())
        return load_key, fetch_map, label

    def test_video_uses_last_batch_name_directly_in_output_folder(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            first = root / "batch_first"
            last = root / "batch_last"
            output = root / "output"
            for folder in (first, last, output):
                folder.mkdir()
            for index, folder in enumerate((first, last)):
                self.assertTrue(cv2.imwrite(
                    str(folder / "photo.jpg"), np.zeros((20, 20, 3), dtype=np.uint8)
                ))
                with (folder / "live_detections.csv").open("w", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow(["capture_time_est", "picture", "latitude", "longitude"])
                    writer.writerow([
                        f"2026-12-15T12:00:0{index}-05:00", "photo.jpg", "", "",
                    ])
            old_output = output / "roadside-video-with-google-map.mp4"
            old_output.write_bytes(b"old video")

            def encode(command, check):
                self.assertTrue(check)
                self.assertEqual(len(list(Path(command[-1]).parent.glob("*.png"))), 2)
                Path(command[-1]).write_bytes(b"new video")

            with (
                patch("sys.argv", [
                    "render_google_map_video.py", "--batch-folder", str(first),
                    "--batch-folder", str(last), "--output-folder", str(output),
                ]),
                patch("render_google_map_video.shutil.which", return_value="ffmpeg"),
                patch("render_google_map_video.subprocess.run", side_effect=encode),
            ):
                render_google_map_video.main()
                self.assertEqual((output / "batch_last.mp4").read_bytes(), b"new video")
                self.assertEqual(old_output.read_bytes(), b"old video")
                self.assertFalse((output / "batch_first.mp4").exists())
                self.assertFalse((first / "batch_last.mp4").exists())
                self.assertFalse((last / "batch_last.mp4").exists())
                self.assertFalse((output / "batch_last").exists())
                (output / "batch_last.mp4").write_bytes(b"previous video")
                render_google_map_video.main()
                self.assertEqual((output / "batch_last.mp4").read_bytes(), b"new video")
                with (
                    patch("render_google_map_video.subprocess.run",
                          side_effect=CalledProcessError(1, "ffmpeg")),
                    self.assertRaises(CalledProcessError),
                ):
                    render_google_map_video.main()
                self.assertEqual((output / "batch_last.mp4").read_bytes(), b"new video")

    def test_video_without_gps_does_not_request_a_map(self):
        with TemporaryDirectory() as temp_dir:
            load_key, fetch_map, label = self.render_batch(temp_dir, [("", ""), ("", "")])
        load_key.assert_not_called()
        fetch_map.assert_not_called()
        self.assertIn("GPS unavailable", [call.args[1] for call in label.call_args_list])

    def test_mixed_gps_records_still_request_a_map(self):
        with TemporaryDirectory() as temp_dir:
            load_key, fetch_map, label = self.render_batch(
                temp_dir, [("", ""), ("40.0", "-70.0")]
            )
        load_key.assert_called_once_with()
        fetch_map.assert_called_once_with((40.0, -70.0), "key")
        self.assertIn("GPS matched", [call.args[1] for call in label.call_args_list])

    def test_map_follows_vehicle_and_reuses_maps_for_nearby_fixes(self):
        with TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            self.assertTrue(cv2.imwrite(
                str(directory / "photo.jpg"), np.zeros((20, 20, 3), dtype=np.uint8)
            ))
            fixes = [
                ("", ""), ("40", "-70"), ("40.0005", "-70.0005"),
                ("40.004", "-70.004"), ("", ""), ("40.008", "-70.008"),
            ]
            rows = [{
                "_batch_folder": str(directory), "picture": "photo.jpg",
                "capture_time_est": f"2026-12-15T12:00:0{index}-05:00",
                "latitude": latitude, "longitude": longitude,
            } for index, (latitude, longitude) in enumerate(fixes)]
            start = (40.0, -70.0)
            colors = [(20, 40, 60), (40, 80, 120), (60, 120, 180)]
            maps = [np.full((340, 340, 3), color, dtype=np.uint8) for color in colors]
            provider = Mock(side_effect=maps[1:])

            render_google_map_video.render_frames(rows, maps[0], start, directory, provider)

            self.assertEqual(provider.call_args_list, [
                unittest.mock.call((40.004, -70.004)),
                unittest.mock.call((40.008, -70.008)),
            ])
            for index, color in enumerate([
                colors[0], colors[0], colors[0], colors[1], colors[1], colors[2],
            ]):
                frame = cv2.imread(str(directory / f"{index:04d}.png"))
                self.assertEqual(tuple(frame[140, 925]), color)
            first = cv2.imread(str(directory / "0001.png"))
            nearby = cv2.imread(str(directory / "0002.png"))
            center = render_google_map_video.world_pixel(start)
            moved = render_google_map_video.world_pixel((40.0005, -70.0005))
            x = 170 + round(moved[0] - center[0])
            y = 170 + round(moved[1] - center[1])
            self.assertEqual(tuple(first[305, 1090]), (100, 230, 145))
            self.assertEqual(tuple(nearby[135 + y, 920 + x]), (100, 230, 145))
            recentered = cv2.imread(str(directory / "0003.png"))
            self.assertEqual(tuple(recentered[305, 1090]), (100, 230, 145))

    def test_map_starts_at_first_fix_not_route_average(self):
        with TemporaryDirectory() as temp_dir:
            load_key, fetch_map, _ = self.render_batch(temp_dir, [
                ("", ""), ("40.0", "-70.0"), ("40.004", "-70.004"),
            ])
        load_key.assert_called_once_with()
        self.assertEqual(fetch_map.call_args_list, [
            unittest.mock.call((40.0, -70.0), "key"),
            unittest.mock.call((40.004, -70.004), "key"),
        ])

    def test_empty_photos_do_not_leave_gaps_or_affect_gps(self):
        with TemporaryDirectory() as temp_dir:
            batch = Path(temp_dir)
            csv_path = batch / "live_detections.csv"
            with csv_path.open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["capture_time_est", "picture", "latitude", "longitude"])
                for index, (name, latitude, longitude) in enumerate([
                    ("empty.jpg", "41.0", "-71.0"),
                    ("unreadable.jpg", "42.0", "-72.0"),
                    ("valid.jpg", "", ""),
                ]):
                    writer.writerow([
                        f"2026-12-15T12:00:0{index}-05:00", name, latitude, longitude,
                    ])
            (batch / "empty.jpg").touch()
            (batch / "unreadable.jpg").write_bytes(b"\x00" * 200)
            self.assertTrue(cv2.imwrite(
                str(batch / "valid.jpg"), np.zeros((20, 20, 3), dtype=np.uint8)
            ))

            def encode(command, check):
                self.assertTrue(check)
                frames = Path(command[-1]).parent
                self.assertEqual(sorted(path.name for path in frames.glob("*.png")), ["0000.png"])
                Path(command[-1]).write_bytes(b"video")

            with (
                patch("sys.argv", ["render_google_map_video.py", "--batch-folder", str(batch)]),
                patch("render_google_map_video.shutil.which", return_value="ffmpeg"),
                patch("render_google_map_video.subprocess.run", side_effect=encode),
                patch("render_google_map_video.fetch_map") as fetch_map,
                patch("render_google_map_video.label", wraps=render_google_map_video.label) as label,
                patch("sys.stderr", new_callable=StringIO),
            ):
                render_google_map_video.main()

            fetch_map.assert_not_called()
            self.assertIn("Photo 1/1", label.call_args_list[-1].args[1])


class GPSReceiverTests(unittest.TestCase):
    def test_match_formats_gps_time_in_est(self):
        receiver = GPSReceiver()
        fix_time = datetime(2026, 12, 15, 12, tzinfo=timezone.utc)
        receiver.set_fix((fix_time, 40.0, -70.0))

        matched = receiver.match(fix_time + timedelta(seconds=0.5))

        self.assertEqual(matched["gps_time_est"], "2026-12-15T07:00:00-05:00")
        self.assertNotIn("gps_time_utc", matched)


class CaptureFramesTests(unittest.TestCase):
    def test_failed_camera_read_stops_service(self):
        camera = Mock()
        camera.read.return_value = (False, None)
        stop, failed = Event(), Event()

        with self.assertLogs(level="ERROR"):
            capture_frames(camera, LatestFrame(), stop, failed)

        self.assertTrue(stop.is_set())
        self.assertTrue(failed.is_set())
        camera.release.assert_called_once()

    def test_camera_exception_stops_service(self):
        camera = Mock()
        camera.read.side_effect = OSError("camera error")
        stop, failed = Event(), Event()

        with self.assertLogs(level="ERROR"):
            capture_frames(camera, LatestFrame(), stop, failed)

        self.assertTrue(stop.is_set())
        self.assertTrue(failed.is_set())
        camera.release.assert_called_once()

    def test_shutdown_during_read_is_not_a_failure(self):
        stop, failed = Event(), Event()
        camera = Mock()

        def finish_read():
            stop.set()
            return False, None

        camera.read.side_effect = finish_read
        capture_frames(camera, LatestFrame(), stop, failed)

        self.assertFalse(failed.is_set())
        camera.release.assert_called_once()


class DrawSummaryTests(unittest.TestCase):
    def test_includes_captured_timestamp_in_requested_format(self):
        image = Mock(shape=(100, 100, 3))
        captured_at = datetime(2026, 12, 15, 19, 3, 27, tzinfo=timezone.utc)

        with patch(
            "run_with_server.cv2.copyMakeBorder", return_value=Mock()
        ) as border:
            with patch("run_with_server.cv2.putText") as put_text:
                draw_summary(image, [], {}, captured_at)

        border.assert_called_once()
        self.assertIn("2026-12-15-14-03-27 EST", put_text.call_args_list[0].args[1])


class DetectorControllerTests(unittest.TestCase):
    def test_defaults_to_general_and_switches_models(self):
        general_model = Mock()
        roadside_model = Mock()
        controller = DetectorController(
            general_model, {"image_size": 320, "confidence": 0.1}
        )

        self.assertEqual(controller.mode, "object")
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "model").mkdir()
            weights = root / "model" / "trash-detection-yolo11n.pt"
            weights.touch()
            with (
                patch("run_with_server.ROOT", root),
                patch("run_with_server.YOLO", return_value=roadside_model) as yolo,
            ):
                self.assertEqual(controller.select("roadside"), "roadside")
                yolo.assert_called_once_with(str(weights), task="detect")
        controller.predict("frame")
        roadside_model.predict.assert_called_once_with("frame")

        with patch("run_with_server.YOLO", return_value=general_model):
            self.assertEqual(controller.select("object"), "object")
        self.assertEqual(controller.mode, "object")

    def test_missing_roadside_weights_preserves_general_model(self):
        general_model = Mock()
        controller = DetectorController(general_model, {"image_size": 320})
        with TemporaryDirectory() as temp_dir:
            with patch("run_with_server.ROOT", Path(temp_dir)):
                with self.assertRaisesRegex(FileNotFoundError, "weights missing"):
                    controller.select("roadside")
        self.assertEqual(controller.mode, "object")
        controller.predict("frame")
        general_model.predict.assert_called_once_with("frame")

    def test_rejects_unknown_detector_mode(self):
        controller = DetectorController(Mock(), {"image_size": 320})
        with self.assertRaisesRegex(ValueError, "Unknown detector mode"):
            controller.select("unknown")


class SavingTests(unittest.TestCase):
    def test_ui_start_and_stop_actions_toggle_saving(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        saving = SaveBatch(Path(temporary.name) / "detections")
        detectors = Mock()
        detectors.mode = "object"
        detectors.select.side_effect = lambda mode: setattr(
            detectors, "mode", mode
        ) or mode
        server = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            preview_handler(LatestFrame(), Event(), saving, detectors),
        )
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{server.server_port}/") as response:
                page = response.read().decode("utf-8")
            self.assertIn('id="start"', page)
            self.assertIn(
                'id="start" type="button" class="" aria-pressed="false"', page
            )
            self.assertIn(
                'id="stop" type="button" class="active" aria-pressed="true"', page
            )
            self.assertIn('id="object-detector" type="button" class="active"', page)
            self.assertIn('id="roadside-detector" type="button" class=""', page)
            self.assertIn('src="/stream"', page)
            request = Request(
                f"http://127.0.0.1:{server.server_port}/start", method="POST"
            )
            with urlopen(request) as response:
                self.assertEqual(response.status, 200)
                started = json.loads(response.read())
            self.assertEqual(started["status"], "saving")
            first_batch = saving.current_dir()
            self.assertEqual(first_batch.name, started["batch"])
            self.assertTrue(first_batch.is_dir())
            request = Request(
                f"http://127.0.0.1:{server.server_port}/stop", method="POST"
            )
            with urlopen(request) as response:
                self.assertEqual(response.status, 200)
                self.assertEqual(response.read(), b'{"status":"stopped"}')
            self.assertFalse(saving.is_set())
            self.assertIsNone(saving.current_dir())
            request = Request(
                f"http://127.0.0.1:{server.server_port}/start", method="POST"
            )
            with urlopen(request) as response:
                restarted = json.loads(response.read())
            self.assertNotEqual(restarted["batch"], first_batch.name)
            request = Request(
                f"http://127.0.0.1:{server.server_port}/detector",
                data=b'{"mode":"roadside"}',
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(request) as response:
                self.assertEqual(response.status, 200)
                self.assertEqual(response.read(), b'{"mode":"roadside"}')
            self.assertEqual(detectors.mode, "roadside")
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_detections_are_not_written_until_saving_starts(self):
        with TemporaryDirectory() as temp_dir:
            stop = Event()
            saving = SaveBatch(Path(temp_dir) / "detections")

            class OneFrame:
                def wait_for_next(self, _previous, _stop):
                    stop.set()
                    captured_at = datetime(2026, 12, 15, tzinfo=timezone.utc)
                    return 1, (captured_at, object())

            result = Mock()
            result.names = {0: "car"}
            result.boxes.cls.tolist.return_value = [0]
            result.boxes.conf.tolist.return_value = [0.9]
            result.plot.return_value = object()
            model = Mock()
            model.predict.return_value = [result]

            with (
                patch("run_with_server.ROOT", Path(temp_dir)),
                patch("run_with_server.draw_summary", return_value=object()),
                patch(
                    "run_with_server.cv2.imencode",
                    return_value=(True, Mock(tobytes=Mock(return_value=b"jpeg"))),
                ),
            ):
                run_detection(
                    model, {"image_size": 320, "confidence": 0.1},
                    OneFrame(), Mock(), Mock(match=Mock(return_value={})),
                    stop, saving,
                )

            self.assertFalse((Path(temp_dir) / "detections").exists())

    def test_detections_are_written_after_saving_starts(self):
        with TemporaryDirectory() as temp_dir:
            stop = Event()

            class OneFrame:
                def wait_for_next(self, _previous, _stop):
                    stop.set()
                    captured_at = datetime(2026, 12, 15, tzinfo=timezone.utc)
                    return 1, (captured_at, object())

            result = Mock()
            result.names = {0: "car"}
            result.boxes.cls.tolist.return_value = [0]
            result.boxes.conf.tolist.return_value = [0.9]
            result.plot.return_value = object()
            model = Mock()
            model.predict.return_value = [result]
            saving = SaveBatch(Path(temp_dir) / "detections")
            batch_dir = saving.set()

            with (
                patch("run_with_server.ROOT", Path(temp_dir)),
                patch("run_with_server.draw_summary", return_value=object()),
                patch(
                    "run_with_server.cv2.imencode",
                    return_value=(True, Mock(tobytes=Mock(return_value=b"jpeg"))),
                ),
                patch("run_with_server.cv2.imwrite", return_value=True),
            ):
                run_detection(
                    model, {"image_size": 320, "confidence": 0.1},
                    OneFrame(), Mock(), Mock(match=Mock(return_value={})),
                    stop, saving,
                )

            csv_path = batch_dir / "live_detections.csv"
            self.assertTrue(csv_path.exists())
            expected_name = (
                "live_"
                + datetime(2026, 12, 15, tzinfo=timezone.utc)
                .astimezone(EST)
                .strftime("%Y%m%d_%H%M%S_%fEST")
                + ".jpg"
            )
            csv_text = csv_path.read_text()
            self.assertIn(expected_name, csv_text)
            self.assertIn("2026-12-14T19:00:00-05:00", csv_text)


if __name__ == "__main__":
    unittest.main()
