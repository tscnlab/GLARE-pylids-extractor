"""Verify actual-time sample selection and exact eyelid overlay frame alignment."""

from pathlib import Path
import csv
import json
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image

from benchmarks.inspect_eyelids import (
    apertureDiagnostics, curveSupportDiagnostics, decodeSamples, main, nearestFrame, selectSamples, selectTrials, unixTime,
)
from pylidsPipeline.bundle import buildQc, sha256File


class EyelidReviewTests(unittest.TestCase):
    """Test diagnostic selection without neural inference or changing saved geometry."""

    def test_timestamp_offsets_and_irregular_nearest_frame(self):
        """Explicit UTC offsets agree and irregular samples are selected without an FPS."""
        self.assertEqual(unixTime("2025-02-04T15:00:15.177853+0100"),
                         unixTime("2025-02-04T14:00:15.177853+00:00"))
        self.assertEqual(nearestFrame(np.array([0., .01, .02, .5, .51]), .495), 3)
        self.assertEqual(nearestFrame(np.array([0., 2.]), 1.), 0)
        with self.assertRaises(ValueError):
            nearestFrame(np.array([0., 2.]), 3.)
        with self.assertRaisesRegex(ValueError, "UTC offset"):
            unixTime("2025-02-04T15:00:15")

    def test_calibration_determines_bright_condition_not_condition_number(self):
        """Choose early/middle/late strongest trials and a dark comparison deterministically."""
        levels = {0: {"photopic_lux": 0}, 1: {"photopic_lux": 100}, 5: {"photopic_lux": 20}}
        events = [{"participant_id": "300", "trial": str(index), "condition": "1"}
                  for index in (1, 3, 5, 7, 9, 11)]
        events.append({"participant_id": "300", "trial": "2", "condition": "0"})
        chosen = selectTrials(events, "300", levels)
        self.assertEqual([row["trial"] for row in chosen], [1, 7, 11, 2])

    def test_landmark_pairs_gate_strictly_and_low_gap_is_only_a_diagnostic_selection(self):
        """The documented 15 upper/lower pairs exclude confidence exactly 0.2."""
        data = {"dlc_kpts_x": np.tile(np.arange(32), (10, 1)).astype(float),
                "dlc_kpts_y": np.zeros((10, 32)), "dlc_confidence": np.full((10, 32), .5)}
        data["dlc_kpts_y"][:, 17:32] = 8
        data["dlc_kpts_y"][5, 17:32] = 1
        data["dlc_confidence"][0] = .2
        gap, pairs, motion = apertureDiagnostics(data)
        self.assertEqual(pairs[0], 0)
        self.assertTrue(np.isnan(gap[0]))
        self.assertEqual(gap[5], 1)
        times = np.arange(10)*.1
        onset = "1970-01-01T00:00:00+00:00"
        trials = [{"trial": 1, "condition": 5, "selection": "bright", "lights_on_pupil_ts": onset}]
        samples = selectSamples(times, trials, gap, motion, [.2], [.3, .7], [-.1, 0, .1])
        narrow = [sample for sample in samples if sample["role"] == "narrow_gap_context"]
        self.assertEqual([sample["frame"] for sample in narrow], [4, 5, 6])

    def test_sequential_decode_preserves_raw_pixels_and_rotates_only_for_display(self):
        """Raw PNGs match sequential source rows, including the eye0 rotation convention."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root/"source.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (40, 24))
            if not writer.isOpened():
                self.skipTest("MJPEG encoder unavailable")
            for index in range(6):
                frame = np.full((24, 40, 3), index*25, np.uint8)
                frame[:8, :10] = [10, 100, 200]
                writer.write(frame)
            writer.release()
            capture = cv2.VideoCapture(str(video))
            reference = []
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                reference.append(frame)
            capture.release()
            data = {"dlc_kpts_x": np.full((6, 32), 12.), "dlc_kpts_y": np.full((6, 32), 10.),
                    "dlc_confidence": np.full((6, 32), .5), "eyelid_x": np.ones((6, 100)),
                    "eyelid_up_y": np.ones((6, 100)), "eyelid_lo_y": np.full((6, 100), 12.)}
            record = {"frame": 4, "eye": "eye0", "trial": 1, "condition": 5,
                      "role": "test", "relative_seconds": .4, "supported_pairs": 15, "aperture_px": 2}
            decodeSamples(video, root, data, [record], True, .2)
            expected = cv2.cvtColor(cv2.rotate(reference[4], cv2.ROTATE_180), cv2.COLOR_BGR2RGB)
            np.testing.assert_array_equal(np.array(Image.open(root/"raw-eye0-000004.png")), expected)
            rendered = np.array(Image.open(root/"eye0-000004.png"))
            np.testing.assert_array_equal(rendered[64:, :40], expected)

    def test_curve_check_distinguishes_extrapolation_from_supported_crossing(self):
        """Outlying curves beyond confident-point x support do not count as internal crossing."""
        data = {"dlc_kpts_x": np.full((1, 32), 5.), "dlc_confidence": np.full((1, 32), .8),
                "eyelid_x": np.array([[0., 5., 10.]]), "eyelid_up_y": np.array([[1000., 2., 1000.]]),
                "eyelid_lo_y": np.array([[0., 3., 0.]])}
        result = curveSupportDiagnostics(data, 0)
        self.assertEqual(result["supported_curve_samples"], 1)
        self.assertEqual(result["crossed_curve_samples"], 0)
        data["eyelid_up_y"][0, 1] = 4
        self.assertEqual(curveSupportDiagnostics(data, 0)["crossed_curve_samples"], 1)

    def test_full_report_verifies_source_and_records_all_artifact_hashes(self):
        """The real diagnostic CLI produces a portable gallery and rejects a changed video."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root/"eye1.mp4"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 1, (40, 24))
            if not writer.isOpened():
                self.skipTest("MP4 encoder unavailable")
            for index in range(40):
                writer.write(np.full((24, 40, 3), index*5, dtype=np.uint8))
            writer.release()
            np.save(root/"eye1_timestamps.npy", np.arange(40, dtype=float))
            (root/"info.player.json").write_text(json.dumps({"start_time_system_s": 0, "start_time_synced_s": 0}))
            data = {"dlc_kpts_x": np.full((40, 32), 12.), "dlc_kpts_y": np.zeros((40, 32)),
                    "dlc_confidence": np.full((40, 32), .5), "eyelid_x": np.ones((40, 100)),
                    "eyelid_up_y": np.ones((40, 100)), "eyelid_lo_y": np.full((40, 100), 10.)}
            data["dlc_kpts_y"][:, 17:] = 10
            bundle = root/"bundles/eye1/eyelid"
            bundle.mkdir(parents=True)
            np.savez(bundle/"dlc_annotation.npz", **data)
            (bundle/"qc.json").write_text(json.dumps(buildQc(data, "eyelid")))
            manifest = {"feature": "eyelid", "eye_id": "eye1", "input_video_sha256": sha256File(video),
                        "npz_sha256": sha256File(bundle/"dlc_annotation.npz"), "qc_sha256": sha256File(bundle/"qc.json"),
                        "extraction_config": {"test_start_frame": 0, "test_duration_frames": None, "rotate_180": False}}
            (bundle/"manifest.json").write_text(json.dumps(manifest))
            events = root/"events.csv"
            with events.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["participant_id", "trial", "condition", "lights_on_pupil_ts"])
                writer.writerows([[300, 1, 5, "1970-01-01T00:00:00+00:00"], [300, 2, 0, "1970-01-01T00:00:00+00:00"]])
            calibration = root/"calibration.csv"
            calibration.write_text("Illuminance [lx] (CIE1931 2°);0;1;2;3;4;5\nX v,mel,D65 (MEDI) [lx];0;1;2;3;4;5\n")
            output = root/"report"
            arguments = ["--recording", str(root), "--bundles", str(root/"bundles"), "--events", str(events),
                         "--calibration", str(calibration), "--participant", "300", "--output", str(output),
                         "--sample-times", "1", "18", "31"]
            report = main(arguments)
            self.assertEqual(len(report["windows"]), 2)
            self.assertTrue((output/"index.html").exists())
            self.assertIn("raw pixels", (output/"index.html").read_text())
            for filename, digest in report["artifacts_sha256"].items():
                self.assertEqual(sha256File(output/filename), digest)
            video.write_bytes(b"changed source")
            arguments[arguments.index(str(output))] = str(root/"different-report")
            with self.assertRaisesRegex(ValueError, "Hash mismatch"):
                main(arguments)


if __name__ == "__main__":
    unittest.main()
