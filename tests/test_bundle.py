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


class PublicationArrayTests(unittest.TestCase):
    """Verify lossless numeric serialization and explicit structural/source flags."""

    def test_known_source_flags_preserve_neighbouring_measurements(self):
        """Each confirmed packet flags its source index only, without changing fits."""
        from pylidsPipeline.bundle import publicationArrays
        from pylidsPipeline.source_qc import corruptFrames

        data = {name: np.arange(6, dtype=float).reshape(3, 2)
                for name in ("dlc_kpts_x", "dlc_kpts_y", "dlc_confidence",
                             "eyelid_x", "eyelid_up_y", "eyelid_lo_y")}
        for source, frames in corruptFrames.items():
            for frame in frames:
                with self.subTest(source=source, frame=frame):
                    packed = publicationArrays(data, "eyelid", frame - 1, source)
                    self.assertEqual(packed["source_corrupt"].tolist(), [False, True, False])
                    self.assertTrue(packed["fit_valid"].all())
                    for name, value in data.items():
                        np.testing.assert_array_equal(packed[name], value)
                    unknown = publicationArrays(data, "eyelid", frame - 1, "different-source")
                    self.assertFalse(unknown["source_corrupt"].any())

    def test_ellipse_fields_and_failed_fits_survive_pickle_free_npz(self):
        """Serialization preserves every measurement, including zero failures and NaNs."""
        import tempfile
        from pathlib import Path
        from pylidsPipeline.bundle import publicationArrays, pupilEllipses
        from pylidsPipeline.source_qc import corruptFrames

        source = next(iter(corruptFrames))
        start = corruptFrames[source][0]
        ellipses = np.array([{"center": [12., 9.], "axes": [6., 8.], "angle": 32.},
                             {"center": [0., 0.], "axes": [0., 0.], "angle": 0.}], dtype=object)
        data = {"ellipse": ellipses, "diameter": np.array([7., 0.]),
                "norm_pos": np.array([[.12, .09], [0., 0.]]), "confidence": np.array([.7, .1]),
                "dlc_kpts_x": np.array([[1., np.nan], [2., 3.]]),
                "dlc_kpts_y": np.ones((2, 2)), "dlc_confidence": np.full((2, 2), .7), "id": np.ones(2)}
        packed = publicationArrays(data, "pupil", start, source)
        self.assertNotIn("ellipse", packed)
        self.assertEqual(packed["fit_valid"].tolist(), [True, False])
        self.assertEqual(packed["source_corrupt"].tolist(), [True, False])
        np.testing.assert_array_equal(packed["frame_index"], [start, start + 1])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "published.npz"
            np.savez(path, **packed)
            with np.load(path, allow_pickle=False) as archive:
                restored = {name: archive[name] for name in archive.files}
        for name in set(data) - {"ellipse"}:
            np.testing.assert_array_equal(restored[name], data[name])
        for original, recovered in zip(ellipses, pupilEllipses(restored)):
            for field in ("center", "axes", "angle"):
                np.testing.assert_array_equal(recovered[field], original[field])


if __name__ == "__main__":
    unittest.main()
