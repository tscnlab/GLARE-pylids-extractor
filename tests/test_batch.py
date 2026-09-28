import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pylidsPipeline.batch import extractDataFolders


class BatchExtractionTests(unittest.TestCase):
    def test_defaults_to_both_features_and_requested_output_layout(self):
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            root = Path(temporaryDirectory)
            participant = root / "300"
            participant.mkdir()
            (participant / "eye0.mp4").touch()
            (participant / "eye1.mp4").touch()
            output = root / "exports"
            calls = []

            def fakeExtractOutput(**options):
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
                    testDurationSeconds=3,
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
            self.assertEqual(len(results), 4)

    def test_accepts_one_feature_as_string(self):
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            root = Path(temporaryDirectory)
            participant = root / "300"
            participant.mkdir()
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

    def test_reuses_existing_npz_without_preparing_video(self):
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            root = Path(temporaryDirectory)
            participant = root / "300"
            participant.mkdir()
            (participant / "eye0.mp4").touch()
            (participant / "eye1.mp4").touch()
            output = root / "exports"
            for eye in ("eye0", "eye1"):
                featureFolder = output / "300" / eye / "eyelid"
                featureFolder.mkdir(parents=True)
                (featureFolder / "dlc_annotation.npz").touch()

            with (
                patch("pylidsPipeline.batch.prepareAnalysisVideo") as prepare,
                patch("pylidsPipeline.batch.extractOutput") as extract,
            ):
                results = extractDataFolders(
                    participant,
                    output,
                    features="eyelid",
                    progress=False,
                )

            prepare.assert_not_called()
            extract.assert_not_called()
            self.assertTrue(all(result["reused"] for result in results))


if __name__ == "__main__":
    unittest.main()
