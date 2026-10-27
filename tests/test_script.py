"""Tests for forwarding script arguments to the Pylids batch API."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import extract_pylids


class ScriptTests(unittest.TestCase):
    """Verify command-line parsing and batch invocation."""

    def test_forwards_script_arguments(self):
        """All supported script options are forwarded with correct types."""
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            root = Path(temporaryDirectory)
            first = root / "300"
            second = root / "301"

            with patch("extract_pylids.extractDataFolders", return_value=[]) as extract:
                extract_pylids.main(
                    [
                        "--data-folder",
                        str(first),
                        str(second),
                        "--output-folder",
                        str(root / "exports"),
                        "--features",
                        "pupil",
                        "--pupil-keypoint-cutoff",
                        "0.2",
                        "--test-duration-frames",
                        "300",
                        "--test-start-frame",
                        "120",
                        "--overwrite",
                        "--require-release",
                        "--no-progress",
                    ]
                )

            options = extract.call_args.kwargs
            self.assertEqual(options["dataFolders"], [first, second])
            self.assertEqual(options["features"], ["pupil"])
            self.assertEqual(options["pupilKeypointCutoff"], 0.2)
            self.assertEqual(options["testDurationFrames"], 300)
            self.assertEqual(options["testStartFrame"], 120)
            self.assertTrue(options["overwrite"])
            self.assertTrue(options["requireRelease"])
            self.assertFalse(options["progress"])


if __name__ == "__main__":
    unittest.main()
