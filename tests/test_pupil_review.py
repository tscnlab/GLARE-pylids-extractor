"""Check confidence-gate diagnostics, sampling and exact decoded frame alignment."""

from pathlib import Path
import json
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from benchmarks.inspect_pupil import classifyFrames, decodeReview, ellipsePoints, main, selectFrames
from pylidsPipeline.bundle import sha256File


class PupilReviewTests(unittest.TestCase):
    """Exercise scientific alignment and sampling without neural-network inference."""

    def data(self, length):
        """Return simple saved outputs for a synthetic video of the given length."""
        return {
            "dlc_kpts_x": np.full((length, 16), 10.),
            "dlc_kpts_y": np.full((length, 16), 10.),
            "dlc_confidence": np.full((length, 16), .8),
            "ellipse": np.array([dict(center=[10., 10.], axes=[8., 4.], angle=0.)
                                  for _ in range(length)], dtype=object),
            "diameter": np.full(length, 6.),
        }

    def testStrictConfidenceGateAndGeometry(self):
        """Confidence exactly .4 is excluded; positive geometry is checked separately."""
        data = self.data(3)
        data["dlc_confidence"][0] = .4
        data["dlc_confidence"][1, 6:] = .4
        data["ellipse"][2]["axes"] = [0., 0.]
        counts, eligible, positive = classifyFrames(data)
        np.testing.assert_array_equal(counts, [0, 6, 16])
        np.testing.assert_array_equal(eligible, [False, True, True])
        np.testing.assert_array_equal(positive, [True, True, False])

    def testReproducibleStrataAndLargestDiameter(self):
        """Sampling is deterministic, distinct and includes each bin's largest fit."""
        counts = np.tile([8, 8, 6, 7, 4, 5, 3, 0, 2, 16], 4)
        positive = counts >= 6
        diameters = np.arange(len(counts), dtype=float) * positive
        first = selectFrames(counts, positive, diameters, 20261022, bins=4)
        self.assertEqual(first, selectFrames(counts, positive, diameters, 20261022, bins=4))
        self.assertEqual(len(first), 24)
        self.assertEqual(len({s["frame"] for s in first}), 24)
        for binIndex in range(4):
            subset = [s for s in first if s["bin"] == binIndex]
            self.assertEqual(len(subset), 6)
            largest = next(s for s in subset if s["category"] == "largest_diameter_in_bin")
            self.assertEqual(largest["frame"], 10 * binIndex + 9)

    def testEllipseUsesFullAxisLengthsAndDegrees(self):
        """The drawn outline matches the saved Pylids geometry convention."""
        points = ellipsePoints(dict(center=[10., 20.], axes=[8., 4.], angle=90.), count=5)
        np.testing.assert_allclose(points[:2], [[10., 24.], [8., 20.]])

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is required for diagnostic clips")
    def testSequentialFramesMatchSavedIndicesWithIrregularTimestamps(self):
        """Irregular source timing cannot change the sampled frames or clip row alignment."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "test.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (40, 24))
            if not writer.isOpened():
                self.skipTest("MJPEG video encoder unavailable")
            for index in range(12):
                writer.write(np.full((24, 40, 3), index * 18, dtype=np.uint8))
            writer.release()
            irregularVideo = root / "irregular.mp4"
            subprocess.run([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video),
                "-vf", "setpts=if(lt(N\\,6)\\,N/(10*TB)\\,(N+6)/(10*TB))",
                "-fps_mode", "vfr", "-c:v", "mjpeg", "-q:v", "2", str(irregularVideo),
            ], check=True)
            video = irregularVideo
            reference = []
            capture = cv2.VideoCapture(str(video))
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                reference.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            capture.release()
            samples = [dict(frame=index, bin=0, category="test") for index in (0, 5, 11)]
            clips = [dict(frame=5, category="test")]
            data = self.data(12)
            counts, _, positive = classifyFrames(data)
            args = SimpleNamespace(context_frames=2, playback_fps=5, cutoff=.4)
            decodeReview(video, root, data, samples, clips, counts, positive, args)
            for sample in samples:
                image = np.array(Image.open(root / f"frame-{sample['frame']:06d}.png"))
                np.testing.assert_array_equal(image[68:, :40], reference[sample["frame"]])
            clip = cv2.VideoCapture(str(root / "clip-000005.mp4"))
            self.assertEqual(int(clip.get(cv2.CAP_PROP_FRAME_COUNT)), 5)
            clip.release()

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is required for diagnostic clips")
    def testFullReviewChecksInputIdentityAndWritesProvenance(self):
        """The real CLI rejects a replaced source and records all generated artifacts."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "eye1.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (40, 24))
            if not writer.isOpened():
                self.skipTest("MJPEG video encoder unavailable")
            for index in range(24):
                writer.write(np.full((24, 40, 3), index * 9, dtype=np.uint8))
            writer.release()
            bundle = root / "bundle"
            bundle.mkdir()
            np.savez(bundle / "dlc_annotation.npz", **self.data(24))
            manifest = {"extraction_config": {"feature": "pupil", "eye_id": "eye1",
                         "rotate_180": False, "test_duration_frames": None,
                         "pupil_fit": {"keypoint_confidence_cutoff": .3}},
                        "analysis_video": {"sha256": "wrong"},
                        "npz_sha256": sha256File(bundle / "dlc_annotation.npz")}
            manifestPath = bundle / "manifest.json"
            manifestPath.write_text(json.dumps(manifest))
            output = root / "review"
            arguments = ["inspect_pupil.py", "--video", str(video), "--bundle", str(bundle),
                         "--output", str(output), "--bins", "2", "--context-frames", "2"]
            with patch("sys.argv", arguments):
                with self.assertRaisesRegex(ValueError, "Source hash"):
                    main()
            self.assertFalse(output.exists())
            manifest["analysis_video"]["sha256"] = sha256File(video)
            manifestPath.write_text(json.dumps(manifest))
            with patch("sys.argv", arguments):
                main()
            report = json.loads((output / "review.json").read_text())
            self.assertEqual(report["source_sha256"], sha256File(video))
            self.assertEqual(report["summary"]["positive_saved_fits"], 24)
            self.assertEqual(report["minimum_points"], 6)
            self.assertEqual(report["parameters"]["cutoff"], .3)
            for filename, digest in report["artifacts_sha256"].items():
                self.assertEqual(sha256File(output / filename), digest)
            self.assertTrue((output / "index.html").exists())


if __name__ == "__main__":
    unittest.main()
