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
        """FFmpeg receives both eye0 rotation and duration arguments."""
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
                    testDurationSeconds=5,
                )

            self.assertTrue(result.is_file())
            self.assertIn("hflip,vflip", commands[0])
            self.assertIn("5", commands[0])

    def test_matching_prepared_video_is_reused(self):
        """A prepared video with matching manifest is reused unchanged."""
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
            self.assertEqual(run.call_count, 1)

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


if __name__ == "__main__":
    unittest.main()
