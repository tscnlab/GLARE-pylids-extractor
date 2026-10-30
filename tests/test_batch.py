"""Tests for multi-eye and multi-feature Pylids batch orchestration."""

import tempfile
import json
import numpy as np
import unittest
from pathlib import Path
from unittest.mock import patch

from pylidsPipeline.batch import extractDataFolders


class BatchExtractionTests(unittest.TestCase):
    """Verify feature defaults, output paths, hashing, and option forwarding."""

    def test_defaults_to_both_features_and_requested_output_layout(self):
        """Default extraction schedules both features for both eyes."""
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            root = Path(temporaryDirectory)
            participant = root / "300"
            participant.mkdir()
            for eye in ("eye0", "eye1"):
                np.save(participant / (eye + "_timestamps.npy"), np.arange(400) / 120 + 1000)
            (participant / "info.player.json").write_text(json.dumps({"start_time_system_s": 2000, "start_time_synced_s": 1000}))
            (participant / "eye0.mp4").touch()
            (participant / "eye1.mp4").touch()
            output = root / "exports"
            calls = []

            def fakeExtractOutput(**options):
                """Record extraction options and return a synthetic result."""
                calls.append(options)
                return {
                    "output": str(Path(options["outputFolder"]) / "dlc_annotation.npz"),
                    "reused": False,
                }

            with (
                patch(
                    "pylidsPipeline.batch.prepareAnalysisVideo",
                    side_effect=lambda **options: options["sourceVideo"],
                ) as prepare,
                patch("pylidsPipeline.batch.extractOutput", side_effect=fakeExtractOutput),
            ):
                results = extractDataFolders(
                    participant,
                    output,
                    testDurationFrames=300,
                    progress=False,
                )

            self.assertEqual(
                [(call["feature"], call["eyeId"]) for call in calls],
                [
                    ("eyelid", "eye0"),
                    ("eyelid", "eye1"),
                    ("pupil", "eye0"),
                    ("pupil", "eye1"),
                ],
            )
            self.assertEqual(
                [
                    Path(call["outputFolder"]).relative_to(output.resolve())
                    for call in calls
                ],
                [
                    Path("300/eye0/eyelid"),
                    Path("300/eye1/eyelid"),
                    Path("300/eye0/pupil"),
                    Path("300/eye1/pupil"),
                ],
            )
            self.assertEqual(prepare.call_count, 2)
            self.assertTrue(
                all(call.kwargs["sourceVideoSha256"] is None for call in prepare.call_args_list)
            )
            self.assertTrue(
                all(call["sourceVideoSha256"] is None for call in calls)
            )
            self.assertEqual(len(results), 4)
            self.assertTrue(all(call["pupilKeypointCutoff"] == 0.3 for call in calls))

    def test_full_run_hashes_each_eye_once_for_both_features(self):
        """A full run shares one source hash per eye across both features."""
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            root = Path(temporaryDirectory)
            participant = root / "300"
            participant.mkdir()
            for eye in ("eye0", "eye1"):
                np.save(participant / (eye + "_timestamps.npy"), np.arange(400) / 120 + 1000)
            (participant / "info.player.json").write_text(json.dumps({"start_time_system_s": 2000, "start_time_synced_s": 1000}))
            (participant / "eye0.mp4").write_bytes(b"eye0")
            (participant / "eye1.mp4").write_bytes(b"eye1")

            with (
                patch(
                    "pylidsPipeline.batch.prepareAnalysisVideo",
                    side_effect=lambda **options: options["sourceVideo"],
                ),
                patch(
                    "pylidsPipeline.batch.extractOutput",
                    side_effect=lambda **options: {
                        "output": str(
                            Path(options["outputFolder"]) / "dlc_annotation.npz"
                        ),
                        "reused": False,
                    },
                ) as extract,
                patch(
                    "pylidsPipeline.batch.sha256File",
                    side_effect=lambda path: "eye0-hash" if path.name == "eye0.mp4" else "eye1-hash" if path.name == "eye1.mp4" else "timing-hash",
                ) as sha256,
            ):
                extractDataFolders(participant, root / "exports", progress=False)

            self.assertEqual(sum(call.args[0].suffix == ".mp4" for call in sha256.call_args_list), 2)
            self.assertEqual(
                [call.kwargs["sourceVideoSha256"] for call in extract.call_args_list],
                ["eye0-hash", "eye1-hash", "eye0-hash", "eye1-hash"],
            )

    def test_accepts_one_feature_as_string(self):
        """A scalar feature name schedules only that feature."""
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            root = Path(temporaryDirectory)
            participant = root / "300"
            participant.mkdir()
            for eye in ("eye0", "eye1"):
                np.save(participant / (eye + "_timestamps.npy"), np.arange(400) / 120 + 1000)
            (participant / "info.player.json").write_text(json.dumps({"start_time_system_s": 2000, "start_time_synced_s": 1000}))
            (participant / "eye0.mp4").touch()
            (participant / "eye1.mp4").touch()

            with (
                patch(
                    "pylidsPipeline.batch.prepareAnalysisVideo",
                    side_effect=lambda **options: options["sourceVideo"],
                ),
                patch(
                    "pylidsPipeline.batch.extractOutput",
                    side_effect=lambda **options: {
                        "output": str(Path(options["outputFolder"]) / "dlc_annotation.npz"),
                        "reused": False,
                    },
                ) as extract,
            ):
                results = extractDataFolders(
                    participant,
                    root / "exports",
                    features="pupil",
                    progress=False,
                )

            self.assertEqual(extract.call_count, 2)
            self.assertTrue(all(result["feature"] == "pupil" for result in results))

    def test_passes_source_and_transform_settings_to_extraction(self):
        """Prepared-video identity and transform settings reach extraction."""
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            root = Path(temporaryDirectory)
            participant = root / "300"
            participant.mkdir()
            for eye in ("eye0", "eye1"):
                np.save(participant / (eye + "_timestamps.npy"), np.arange(400) / 120 + 1000)
            (participant / "info.player.json").write_text(json.dumps({"start_time_system_s": 2000, "start_time_synced_s": 1000}))
            (participant / "eye0.mp4").touch()
            (participant / "eye1.mp4").touch()
            output = root / "exports"

            with (
                patch(
                    "pylidsPipeline.batch.prepareAnalysisVideo",
                    side_effect=lambda **options: options["sourceVideo"],
                ) as prepare,
                patch(
                    "pylidsPipeline.batch.extractOutput",
                    side_effect=lambda **options: {
                        "output": str(Path(options["outputFolder"]) / "dlc_annotation.npz"),
                        "reused": False,
                    },
                ) as extract,
            ):
                results = extractDataFolders(
                    participant,
                    output,
                    features="eyelid",
                    testStartFrame=120,
                    testDurationFrames=240,
                    progress=False,
                )

            firstOptions = extract.call_args_list[0].kwargs
            secondOptions = extract.call_args_list[1].kwargs
            self.assertEqual(
                firstOptions["sourceVideo"],
                (participant / "eye0.mp4").resolve(),
            )
            self.assertTrue(firstOptions["rotate180"])
            self.assertFalse(secondOptions["rotate180"])
            self.assertEqual(firstOptions["testStartFrame"], 120)
            self.assertEqual(firstOptions["testDurationFrames"], 240)
            self.assertTrue(
                all(
                    call.kwargs["testStartFrame"] == 120
                    for call in prepare.call_args_list
                )
            )
            self.assertTrue(
                all(
                    call.kwargs["testDurationFrames"] == 240
                    for call in prepare.call_args_list
                )
            )
            self.assertTrue(all(not result["reused"] for result in results))


class NativeTimingTests(unittest.TestCase):
    """Check original timing/recording identity and refusal of incomplete native inputs."""

    def test_irregular_native_samples_roundtrip_without_interpolation(self):
        """Original clock values and source-frame offsets are preserved exactly."""
        import csv
        from pylidsPipeline.timing import readEyeTiming, writeEyeTiming

        with tempfile.TemporaryDirectory() as temporary:
            recording = Path(temporary) / "300/000"
            recording.mkdir(parents=True)
            values = np.array([1532.000123, 1532.00987, 1532.024323, 1532.030001])
            np.save(recording / "eye1_timestamps.npy", values)
            (recording / "info.player.json").write_text(json.dumps({"start_time_system_s": 2000., "start_time_synced_s": 1000.}))
            samples, metadata = readEyeTiming(recording / "eye1.mp4", "eye1", 1, 2)
            path = Path(temporary) / "published.csv"
            writeEyeTiming(path, samples, 1)
            with path.open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([int(row["frame_index"]) for row in rows], [1, 2])
            np.testing.assert_array_equal([float(row["pupil_timestamp"]) for row in rows], values[1:3])
            self.assertEqual(metadata["recording_id"], "000")
            self.assertEqual(metadata["system_time_offset_s"], 1000.)
            with self.assertRaises(FileExistsError):
                writeEyeTiming(path, samples, 1)

    def test_missing_timing_fails_before_measurement_outputs(self):
        """Publication extraction cannot silently omit the eye clock."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "300").mkdir()
            for eye in ("eye0", "eye1"):
                (root / "300" / (eye + ".mp4")).touch()
            with self.assertRaises(FileNotFoundError):
                extractDataFolders(root / "300", root / "out", progress=False)
            self.assertFalse((root / "out").exists())


if __name__ == "__main__":
    unittest.main()
