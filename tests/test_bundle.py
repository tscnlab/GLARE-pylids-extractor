"""Tests for Pylids array integrity and quality-control metrics."""

import unittest

import numpy as np

from pylidsPipeline.bundle import buildQc


class PylidsQcTests(unittest.TestCase):
    """Verify pupil and eyelid fit validation across frames."""

    def test_reports_valid_pupil_fits_from_pylids_ellipse_objects(self):
        """Valid ellipse objects produce passing pupil-fit QC."""
        ellipses = np.array(
            [
                {"center": [10.0, 11.0], "axes": [4.0, 3.0], "angle": 2.0},
                {"center": [12.0, 13.0], "axes": [5.0, 4.0], "angle": 3.0},
            ],
            dtype=object,
        )
        data = {
            "dlc_kpts_x": np.ones((2, 4)),
            "dlc_kpts_y": np.ones((2, 4)),
            "dlc_confidence": np.full((2, 4), 0.9),
            "ellipse": ellipses,
            "confidence": np.full(2, 0.9),
            "norm_pos": np.full((2, 2), 0.5),
            "diameter": np.full(2, 4.0),
        }

        qc = buildQc(data, "pupil")

        self.assertEqual(qc["integrity_status"], "pass")
        self.assertEqual(qc["valid_fit_frame_count"], 2)
        self.assertEqual(qc["valid_fit_fraction"], 1.0)

    def test_reports_invalid_eyelid_fit_frames(self):
        """Non-finite eyelid coordinates are counted as invalid fits."""
        data = {
            "dlc_kpts_x": np.ones((2, 4)),
            "dlc_kpts_y": np.ones((2, 4)),
            "dlc_confidence": np.array([[0.9, 0.8], [0.2, 0.4]]),
            "eyelid_up_y": np.array([[1.0, 1.0], [np.nan, np.nan]]),
            "eyelid_lo_y": np.array([[1.0, 1.0], [np.nan, np.nan]]),
            "eyelid_x": np.array([[1.0, 1.0], [np.nan, np.nan]]),
        }

        qc = buildQc(data, "eyelid")

        self.assertEqual(qc["integrity_status"], "pass")
        self.assertEqual(qc["frame_count"], 2)
        self.assertEqual(qc["valid_fit_frame_count"], 1)
        self.assertEqual(qc["low_confidence_frame_count"], 1)

    def test_fails_inconsistent_array_lengths(self):
        """Arrays with inconsistent frame counts fail integrity QC."""
        data = {
            "dlc_kpts_x": np.ones((2, 4)),
            "dlc_kpts_y": np.ones((1, 4)),
            "dlc_confidence": np.ones((2, 4)),
            "eyelid_up_y": np.ones((2, 3)),
            "eyelid_lo_y": np.ones((2, 3)),
            "eyelid_x": np.ones((2, 3)),
        }

        qc = buildQc(data, "eyelid")

        self.assertEqual(qc["integrity_status"], "fail")
        self.assertFalse(qc["consistent_frame_counts"])


if __name__ == "__main__":
    unittest.main()
