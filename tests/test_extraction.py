import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from pylidsPipeline.extraction import extractOutput


class PylidsExtractionTests(unittest.TestCase):
    def test_calls_eyelid_model_and_verifies_npz(self):
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            root = Path(temporaryDirectory)
            video = root / "eye0.mp4"
            video.touch()
            output = root / "output"
            pylids = Mock()

            def fakeAnalyze(**options):
                Path(options["dest_folder"], "dlc_annotation.npz").touch()

            pylids.analyze_video.side_effect = fakeAnalyze
            with patch("pylidsPipeline.extraction._loadPylids", return_value=pylids):
                result = extractOutput(video, output, "eye0", "eyelid", batchSize=4)

            options = pylids.analyze_video.call_args.kwargs
            self.assertEqual(options["model_name"], "pytorch-eyelid-v1")
            self.assertEqual(options["eye_id"], 0)
            self.assertEqual(options["batch_sz"], 4)
            self.assertTrue(options["save_npz"])
            self.assertFalse(result["reused"])

    def test_existing_output_is_reused(self):
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            root = Path(temporaryDirectory)
            video = root / "eye1.mp4"
            video.touch()
            output = root / "output"
            output.mkdir()
            (output / "dlc_annotation.npz").touch()

            with patch("pylidsPipeline.extraction._loadPylids") as load:
                result = extractOutput(video, output, "eye1", "pupil")

            load.assert_not_called()
            self.assertTrue(result["reused"])


if __name__ == "__main__":
    unittest.main()
