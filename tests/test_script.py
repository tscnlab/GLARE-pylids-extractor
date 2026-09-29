import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import extract_pylids


class ScriptTests(unittest.TestCase):
    def test_forwards_script_arguments(self):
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
                        "--test-duration-seconds",
                        "2.5",
                        "--overwrite",
                        "--require-release",
                        "--no-progress",
                    ]
                )

            options = extract.call_args.kwargs
            self.assertEqual(options["dataFolders"], [first, second])
            self.assertEqual(options["features"], ["pupil"])
            self.assertEqual(options["testDurationSeconds"], 2.5)
            self.assertTrue(options["overwrite"])
            self.assertTrue(options["requireRelease"])
            self.assertFalse(options["progress"])


if __name__ == "__main__":
    unittest.main()
