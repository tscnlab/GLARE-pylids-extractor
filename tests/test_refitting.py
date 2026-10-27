"""Verify complete pupil refitting preserves predictions and source-bundle lineage."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import refit_pupil
from pylidsPipeline.bundle import buildQc, matchingExport, sha256File, writeJsonAtomic
from pylidsPipeline.pupil import fitPupilFrame
from pylidsPipeline.refitting import refitPupilBundle, refitPupilExports


class PupilBundleRefitTests(unittest.TestCase):
    """Use a three-frame legacy .4 bundle, including one fully rejected frame."""

    def makeBundle(self, folder):
        """Write trusted synthetic predictions, geometry, QC and source metadata."""
        folder.mkdir(parents=True)
        phase = np.linspace(0, 2*np.pi, 16, endpoint=False)
        x, y = np.tile(40+12*np.cos(phase), (3, 1)), np.tile(25+8*np.sin(phase), (3, 1))
        confidence = np.stack([np.full(16, c) for c in (.8, .35, .1)])
        fits = [fitPupilFrame(x[i], y[i], confidence[i], .4) for i in range(3)]
        data = {"dlc_kpts_x": x, "dlc_kpts_y": y, "dlc_confidence": confidence,
                "ellipse": np.array([f[0] for f in fits], dtype=object),
                "diameter": np.array([f[1] for f in fits]),
                "norm_pos": np.array([f[0]["center"] for f in fits])/[100, 50],
                "confidence": confidence.mean(axis=1), "id": np.full(3, 0),
                "timestamp": np.array([7., 7.01, 7.035])}
        np.savez(folder/"dlc_annotation.npz", **data)
        writeJsonAtomic(buildQc(data, "pupil"), folder/"qc.json")
        manifest = {"feature": "pupil", "eye_id": "eye0", "model_id": "pytorch-pupil-v1",
                    "export_schema_version": "1.1.0", "extractor_version": "0.1.2",
                    "input_video_identity": {"sha256": "video"},
                    "extraction_config": {"feature": "pupil", "rotate_180": True,
                                          "test_start_frame": 120, "test_duration_frames": 3},
                    "analysis_video": {"frame_count": 3, "frame_width": 100, "frame_height": 50},
                    "npz_sha256": sha256File(folder/"dlc_annotation.npz"),
                    "qc_sha256": sha256File(folder/"qc.json")}
        writeJsonAtomic(manifest, folder/"manifest.json")
        return data, manifest

    def testRefittingAndRoundTripRetainEveryOriginalPrediction(self):
        """Refitting .4 -> .3 -> .4 changes geometry and preserves all frame identities."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, original = self.makeBundle(root/"source")
            originalHashes = {p.name: sha256File(p) for p in (root/"source").iterdir()}
            result = refitPupilBundle(root/"source", root/"relaxed", .3)
            self.assertEqual(result["valid_fit_frame_count"], 2)
            with np.load(root/"relaxed/dlc_annotation.npz", allow_pickle=True) as archive:
                self.assertEqual(set(archive.files), set(data))
                for key in set(data)-{"ellipse", "diameter", "norm_pos"}:
                    np.testing.assert_array_equal(archive[key], data[key])
                self.assertEqual(archive["diameter"][2], 0.)
                np.testing.assert_allclose(archive["norm_pos"][1], [.4, .5])
            derived = json.loads((root/"relaxed/manifest.json").read_text())
            self.assertEqual(derived["operation"], "pupil_refit")
            self.assertEqual(derived["parent_bundle"]["manifest"], original)
            self.assertEqual(derived["parent_bundle"]["manifest_sha256"], originalHashes["manifest.json"])
            self.assertEqual(derived["extraction_config"]["pupil_fit"]["keypoint_confidence_cutoff"], .3)
            self.assertIsNone(matchingExport(root/"relaxed", derived["input_video_identity"],
                                            derived["extraction_config"], derived["extractor_version"]))
            refitPupilBundle(root/"relaxed", root/"roundtrip", .4)
            with np.load(root/"roundtrip/dlc_annotation.npz", allow_pickle=True) as archive:
                np.testing.assert_allclose(archive["diameter"], data["diameter"], atol=1e-8)
                np.testing.assert_allclose(archive["norm_pos"], data["norm_pos"], atol=1e-8)
            self.assertEqual(originalHashes, {p.name: sha256File(p) for p in (root/"source").iterdir()})

    def testCohortLayoutAndCLIKeepEyelidsUntouched(self):
        """The command finds pupil bundles recursively and preserves their relative layout."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.makeBundle(root/"source/300/eye0/pupil")
            self.makeBundle(root/"source/300/eye1/pupil")
            eyelid = root/"source/300/eye0/eyelid"
            eyelid.mkdir()
            writeJsonAtomic({"feature": "eyelid"}, eyelid/"manifest.json")
            results = refit_pupil.main(["--input-folder", str(root/"source"),
                                       "--output-folder", str(root/"output"),
                                       "--pupil-keypoint-cutoff", "0.2", "--no-progress"])
            self.assertEqual(len(results), 2)
            for eye in ("eye0", "eye1"):
                self.assertTrue((root/f"output/300/{eye}/pupil/manifest.json").is_file())
            self.assertFalse((root/"output/300/eye0/eyelid").exists())
            self.assertEqual(json.loads((eyelid/"manifest.json").read_text()), {"feature": "eyelid"})

    def testNeverOverwritesOrNestsSource(self):
        """Existing destinations and overlapping roots are refused before any writes."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.makeBundle(root/"source")
            for output in (root/"source", root/"source/derived", root):
                with self.subTest(output=output), self.assertRaises(ValueError):
                    refitPupilExports(root/"source", output)
            (root/"existing").mkdir()
            with self.assertRaises(FileExistsError):
                refitPupilExports(root/"source", root/"existing")

    def testAlteredBundleOrWrongDimensionsAreRejected(self):
        """Source hashes and analysis dimensions are required for reproducible refitting."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, manifest = self.makeBundle(root/"source")
            manifest["analysis_video"]["frame_width"] = 0
            writeJsonAtomic(manifest, root/"source/manifest.json")
            with self.assertRaisesRegex(ValueError, "dimensions"):
                refitPupilBundle(root/"source", root/"output")
            (root/"source/dlc_annotation.npz").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                refitPupilBundle(root/"source", root/"output")
            self.assertFalse((root/"output").exists())


if __name__ == "__main__":
    unittest.main()
