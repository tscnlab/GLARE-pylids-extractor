"""Verify production pupil cutoff application, restoration and cache provenance."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from pylidsPipeline.extraction import extractOutput
from pylidsPipeline.pupil import configuredPupilFit, fitPupilFrame, validatePupilCutoff


class PupilSettingsTests(unittest.TestCase):
    """Exercise the real extraction wrapper with a small model API double."""

    def testScopedCutoffRestoresFunctionAfterFailure(self):
        """A failed extraction cannot leave the configured fitter installed globally."""
        original = Mock(return_value="fit")
        implementation = SimpleNamespace(fit_pupil=original)
        with patch.dict(sys.modules, {"pylids.pylids": implementation}):
            with self.assertRaisesRegex(RuntimeError, "intentional"):
                with configuredPupilFit(.2):
                    self.assertEqual(implementation.fit_pupil(1, 2, 3), "fit")
                    self.assertEqual(original.call_args.kwargs["p_cutoff"], .2)
                    raise RuntimeError("intentional")
        self.assertIs(implementation.fit_pupil, original)

    def testInvalidCutoffsFailBeforeModelLoading(self):
        """NaN, infinity and out-of-range confidence cutoffs are refused."""
        for cutoff in (float("nan"), float("inf"), -.1, 1.1, "invalid"):
            with self.subTest(cutoff=cutoff), self.assertRaises(ValueError):
                validatePupilCutoff(cutoff)

    def testProductionDefaultAndOverrideActuallyReachFitter(self):
        """Confidence .35 creates geometry at the new default and fails at .4."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root/"eye1.mp4"
            video.write_bytes(b"video")
            phase = np.linspace(0, 2*np.pi, 16, endpoint=False)
            x, y, confidence = 70+20*np.cos(phase), 80+15*np.sin(phase), np.full(16, .35)
            calls = []

            def original(x, y, c, p_cutoff=.4, model_type=None):
                """Record the real cutoff and fit the deterministic ellipse points."""
                calls.append(p_cutoff)
                return fitPupilFrame(x, y, c, p_cutoff)

            implementation = SimpleNamespace(fit_pupil=original)

            def analyze(**options):
                """Traverse the same module-global fitter lookup as pinned Pylids."""
                ellipse, diameter = implementation.fit_pupil(x, y, confidence, model_type="pupil")
                data = {"dlc_kpts_x": x[None], "dlc_kpts_y": y[None],
                        "dlc_confidence": confidence[None], "ellipse": np.array([ellipse], dtype=object),
                        "diameter": np.array([diameter]), "norm_pos": np.array([ellipse["center"]])/192,
                        "confidence": np.array([confidence.mean()]), "id": np.array([1])}
                np.savez(Path(options["dest_folder"])/"dlc_annotation.npz", **data)
                return data

            metadata = {"frame_count": 1, "frame_width": 192, "frame_height": 192}
            with (patch.dict(sys.modules, {"pylids.pylids": implementation}),
                  patch("pylidsPipeline.extraction._loadPylids", return_value=SimpleNamespace(analyze_video=analyze)),
                  patch("pylidsPipeline.extraction.videoMetadata", return_value=metadata)):
                result = extractOutput(video, root/"default", "eye1", "pupil")
                extractOutput(video, root/"strict", "eye1", "pupil", pupilKeypointCutoff=.4)
                with self.assertRaisesRegex(FileExistsError, "already exists"):
                    extractOutput(video, root/"default", "eye1", "pupil", pupilKeypointCutoff=.4)
                with self.assertRaises(FileExistsError):
                    extractOutput(video, root/"default", "eye1", "pupil")
            self.assertEqual(calls, [.3, .4])
            self.assertIs(implementation.fit_pupil, original)
            self.assertEqual(result["extraction_config"]["pupil_fit"]["keypoint_confidence_cutoff"], .3)
            self.assertIn("scikit-image", result["pupil_fit_software"])
            defaultQc = json.loads((root/"default/qc.json").read_text())
            strictQc = json.loads((root/"strict/qc.json").read_text())
            self.assertEqual(defaultQc["valid_fit_frame_count"], 1)
            self.assertEqual(strictQc["valid_fit_frame_count"], 0)
            with np.load(root/"default/dlc_annotation.npz", allow_pickle=False) as output:
                np.testing.assert_array_equal(output["dlc_confidence"][0], confidence)


if __name__ == "__main__":
    unittest.main()
