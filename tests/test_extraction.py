"""Tests for Pylids feature bundle extraction and integrity reuse."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from pylidsPipeline.extraction import extractOutput


def eyelidOutput(frameCount=2):
    """Return a minimal valid eyelid result with the requested frame count."""
    return {
        "dlc_kpts_x": np.ones((frameCount, 4)),
        "dlc_kpts_y": np.ones((frameCount, 4)),
        "dlc_confidence": np.full((frameCount, 4), 0.9),
        "eyelid_up_y": np.ones((frameCount, 3)),
        "eyelid_lo_y": np.ones((frameCount, 3)),
        "eyelid_x": np.ones((frameCount, 3)),
        "id": np.zeros(frameCount),
    }


def videoMetadata():
    """Return deterministic video metadata used by extraction tests."""
    return {
        "frame_count": 2,
        "frame_width": 192,
        "frame_height": 192,
    }


class PylidsExtractionTests(unittest.TestCase):
    """Verify NPZ/QC/manifest creation, reuse, and tamper detection."""

    def test_writes_validated_npz_qc_and_manifest_bundle(self):
        """A valid model result creates a complete hashed bundle."""
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            root = Path(temporaryDirectory)
            video = root / "eye0.mp4"
            video.write_bytes(b"video")
            output = root / "output"
            pylids = Mock()
            data = eyelidOutput()

            def fakeAnalyze(**options):
                """Write a valid NPZ and return matching eyelid arrays."""
                np.savez(Path(options["dest_folder"]) / "dlc_annotation.npz", **data)
                return data

            pylids.analyze_video.side_effect = fakeAnalyze
            with (
                patch("pylidsPipeline.extraction._loadPylids", return_value=pylids),
                patch(
                    "pylidsPipeline.extraction.videoMetadata",
                    return_value=videoMetadata(),
                ),
            ):
                result = extractOutput(
                    video,
                    output,
                    "eye0",
                    "eyelid",
                    sourceVideo=video,
                    rotate180=True,
                    testStartFrame=120,
                    testDurationFrames=300,
                    batchSize=4,
                )

            options = pylids.analyze_video.call_args.kwargs
            self.assertEqual(options["model_name"], "pytorch-eyelid-v1")
            self.assertEqual(options["eye_id"], 0)
            self.assertEqual(options["batch_sz"], 4)
            self.assertTrue((output / "dlc_annotation.npz").is_file())
            self.assertTrue((output / "qc.json").is_file())
            self.assertTrue((output / "manifest.json").is_file())
            qc = json.loads((output / "qc.json").read_text())
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(qc["integrity_status"], "pass")
            self.assertEqual(qc["valid_fit_fraction"], 1.0)
            self.assertTrue(manifest["extraction_config"]["rotate_180"])
            self.assertEqual(manifest["extraction_config"]["test_start_frame"], 120)
            self.assertFalse(result["reused"])

    def test_existing_output_is_refused_without_loading_pylids(self):
        """An existing bundle is refused without importing the model."""
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            root = Path(temporaryDirectory)
            video = root / "eye1.mp4"
            video.write_bytes(b"video")
            output = root / "output"
            pylids = Mock()
            data = eyelidOutput()

            def fakeAnalyze(**options):
                """Write the initial valid NPZ used for the reuse check."""
                np.savez(Path(options["dest_folder"]) / "dlc_annotation.npz", **data)
                return data

            pylids.analyze_video.side_effect = fakeAnalyze
            with (
                patch("pylidsPipeline.extraction._loadPylids", return_value=pylids),
                patch(
                    "pylidsPipeline.extraction.videoMetadata",
                    return_value=videoMetadata(),
                ),
            ):
                extractOutput(video, output, "eye1", "eyelid")

            with patch("pylidsPipeline.extraction._loadPylids") as load:
                with self.assertRaises(FileExistsError):
                    extractOutput(video, output, "eye1", "eyelid", pupilKeypointCutoff=.2)

            load.assert_not_called()

    def test_tampered_npz_is_not_reused(self):
        """Changing an NPZ after export prevents silent bundle reuse."""
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            root = Path(temporaryDirectory)
            video = root / "eye1.mp4"
            video.write_bytes(b"video")
            output = root / "output"
            pylids = Mock()
            data = eyelidOutput()

            def fakeAnalyze(**options):
                """Write a valid NPZ before the test tampers with it."""
                np.savez(Path(options["dest_folder"]) / "dlc_annotation.npz", **data)
                return data

            pylids.analyze_video.side_effect = fakeAnalyze
            with (
                patch("pylidsPipeline.extraction._loadPylids", return_value=pylids),
                patch(
                    "pylidsPipeline.extraction.videoMetadata",
                    return_value=videoMetadata(),
                ),
            ):
                extractOutput(video, output, "eye1", "eyelid")
            (output / "dlc_annotation.npz").write_bytes(b"tampered")

            with self.assertRaisesRegex(FileExistsError, "already exists"):
                extractOutput(video, output, "eye1", "eyelid")

    def test_native_sample_mismatch_prevents_publication(self):
        """A missing prediction row cannot be hidden by a successful model return."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            video = root / "eye1.mp4"
            video.write_bytes(b"video")
            data = eyelidOutput()

            def analyze(**options):
                """Write two model rows while the native clock expects three."""
                np.savez(Path(options["dest_folder"]) / "dlc_annotation.npz", **data)
                return data

            with patch("pylidsPipeline.extraction._loadPylids", return_value=Mock(analyze_video=analyze)), \
                    patch("pylidsPipeline.extraction.videoMetadata", return_value=videoMetadata()):
                with self.assertRaisesRegex(RuntimeError, "original eye timestamp"):
                    extractOutput(video, root / "out", "eye1", "eyelid", eyeTiming={"selected_sample_count": 3})
            self.assertFalse((root / "out/manifest.json").exists())
            self.assertFalse((root / "out/dlc_annotation.npz").exists())


if __name__ == "__main__":
    unittest.main()
