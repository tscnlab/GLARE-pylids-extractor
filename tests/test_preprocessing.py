"""Tests for reusable FFmpeg eye-video preprocessing."""

import tempfile
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

from pylidsPipeline.preprocessing import prepareAnalysisVideo


class AnalysisVideoTests(unittest.TestCase):
    """Verify passthrough, transforms, caching, and FFmpeg errors."""

    def test_eye1_full_video_needs_no_preprocessing(self):
        """An unrotated full eye1 video is returned without FFmpeg."""
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            source = Path(temporaryDirectory) / "eye1.mp4"
            source.touch()

            result = prepareAnalysisVideo(
                source,
                Path(temporaryDirectory) / "work",
                "300",
                "eye1",
            )

            self.assertEqual(result, source.resolve())

    def test_ffmpeg_rotates_eye0_and_limits_short_test_video(self):
        """FFmpeg receives frame trim, timestamp reset, rotation, and count."""
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            root = Path(temporaryDirectory)
            source = root / "eye0.mp4"
            source.write_bytes(b"source")
            commands = []

            def fakeRun(command, **options):
                """Record FFmpeg arguments and create its expected output."""
                commands.append(command)
                Path(command[-1]).write_bytes(b"prepared")
                return CompletedProcess(command, 0, "", "")

            with (
                patch("pylidsPipeline.preprocessing.shutil.which", return_value="ffmpeg"),
                patch("pylidsPipeline.preprocessing.subprocess.run", side_effect=fakeRun),
            ):
                result = prepareAnalysisVideo(
                    source,
                    root / "work",
                    "300",
                    "eye0",
                    rotate180=True,
                    testStartFrame=120,
                    testDurationFrames=300,
                )

            self.assertTrue(result.is_file())
            filterExpression = commands[0][commands[0].index("-vf") + 1]
            self.assertIn("hflip,vflip", filterExpression)
            self.assertIn("trim=start_frame=120:end_frame=420", filterExpression)
            self.assertIn("setpts=PTS-STARTPTS", filterExpression)

    def test_start_frame_without_duration_uses_all_remaining_frames(self):
        """Omitting a frame count trims from the selected frame to the end."""
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            root = Path(temporaryDirectory)
            source = Path(temporaryDirectory) / "eye1.mp4"
            source.write_bytes(b"source")

            def fakeRun(command, **options):
                """Create the expected prepared-video placeholder."""
                Path(command[-1]).write_bytes(b"prepared")
                return CompletedProcess(command, 0, "", "")

            with (
                patch("pylidsPipeline.preprocessing.shutil.which", return_value="ffmpeg"),
                patch("pylidsPipeline.preprocessing.subprocess.run", side_effect=fakeRun) as run,
            ):
                prepareAnalysisVideo(
                    source,
                    root / "work",
                    "300",
                    "eye1",
                    testStartFrame=1,
                )

            command = run.call_args.args[0]
            filterExpression = command[command.index("-vf") + 1]
            self.assertIn("trim=start_frame=1", filterExpression)
            self.assertNotIn("end_frame", filterExpression)

    def test_existing_prepared_scratch_is_regenerated(self):
        """A later call regenerates scratch; measurement exports are never resumed."""
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            root = Path(temporaryDirectory)
            source = root / "eye0.mp4"
            source.write_bytes(b"source")

            def fakeRun(command, **options):
                """Create a deterministic prepared-video placeholder."""
                Path(command[-1]).write_bytes(b"prepared")
                return CompletedProcess(command, 0, "", "")

            with (
                patch("pylidsPipeline.preprocessing.shutil.which", return_value="ffmpeg"),
                patch("pylidsPipeline.preprocessing.subprocess.run", side_effect=fakeRun) as run,
            ):
                first = prepareAnalysisVideo(
                    source, root / "work", "300", "eye0", rotate180=True
                )
                second = prepareAnalysisVideo(
                    source, root / "work", "300", "eye0", rotate180=True
                )

            self.assertEqual(first, second)
            self.assertEqual(run.call_count, 2)

    def test_ffmpeg_failure_has_actionable_error(self):
        """FFmpeg stderr is included when preprocessing fails."""
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            root = Path(temporaryDirectory)
            source = root / "eye0.mp4"
            source.write_bytes(b"source")

            with (
                patch("pylidsPipeline.preprocessing.shutil.which", return_value="ffmpeg"),
                patch(
                    "pylidsPipeline.preprocessing.subprocess.run",
                    return_value=CompletedProcess([], 1, "", "encoder unavailable"),
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "encoder unavailable"):
                    prepareAnalysisVideo(
                        source,
                        root / "work",
                        "300",
                        "eye0",
                        rotate180=True,
                    )


class TerminalEditListTests(unittest.TestCase):
    """Check the documented MP4 terminal-frame defect with a real encoded fixture."""

    def test_lossless_remux_recovers_terminal_sample_and_preserves_pixels(self):
        """A shortened edit list hides one JPEG; recovery retains all original decoded pixels."""
        import shutil
        import struct
        import subprocess
        import cv2
        import numpy as np
        from pylidsPipeline.bundle import sha256File

        if not shutil.which("ffmpeg"):
            self.skipTest("FFmpeg is required")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "eye1.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=5",
                            "-frames:v", "5", "-c:v", "mjpeg", "-q:v", "2", str(source)], check=True)

            def decode(path):
                """Return every decoded image from a small fixture."""
                capture = cv2.VideoCapture(str(path))
                frames = []
                while True:
                    ok, image = capture.read()
                    if not ok:
                        break
                    frames.append(image)
                capture.release()
                return frames

            original = decode(source)
            content = bytearray(source.read_bytes())
            edit = content.index(b"elst")
            # FFmpeg's five-frame MJPEG fixture has a version-0 edit list in ms.
            self.assertEqual(content[edit + 4], 0)
            self.assertEqual(struct.unpack_from(">I", content, edit + 12)[0], 1000)
            struct.pack_into(">I", content, edit + 12, 800)
            source.write_bytes(content)
            self.assertEqual(len(decode(source)), 4)
            digest = sha256File(source)
            with patch("pylidsPipeline.preprocessing.terminalEditListSources", {digest}):
                prepared = prepareAnalysisVideo(source, root / "work", "test", "eye1", sourceVideoSha256=digest)
            restored = decode(prepared)
            self.assertEqual(len(restored), 5)
            for expected, actual in zip(original, restored):
                np.testing.assert_array_equal(actual, expected)
            self.assertEqual(sha256File(source), digest)


if __name__ == "__main__":
    unittest.main()
