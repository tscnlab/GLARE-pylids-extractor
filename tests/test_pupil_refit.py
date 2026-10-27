"""Check offline ellipse geometry, strict cutoffs, input integrity and replay guards."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from benchmarks.refit_pupil import manualMetrics, positiveFit, refit, run
from pylidsPipeline.bundle import sha256File


class PupilRefitTests(unittest.TestCase):
    """Use analytic ellipses and tiny verified bundles without loading neural models."""

    def setUp(self):
        """Generate sixteen exact points on an ellipse with known full axis lengths."""
        phase = np.linspace(0, 2*np.pi, 16, endpoint=False)
        self.x, self.y = 20+8*np.cos(phase), 30+6*np.sin(phase)
        self.confidence = np.full(16, .8)

    def testStrictCutoffAndSixPointMinimum(self):
        """Exactly-at-cutoff points are excluded, while a lower cutoff recovers the fit."""
        confidence = np.full(16, .4)
        confidence[:5] = .8
        ellipse, diameter = refit(self.x, self.y, confidence, .4)
        self.assertFalse(positiveFit(ellipse, diameter))
        ellipse, diameter = refit(self.x, self.y, confidence, .3)
        np.testing.assert_allclose(ellipse["center"], [20, 30], atol=1e-8)
        np.testing.assert_allclose(sorted(ellipse["axes"]), [12, 16], atol=1e-8)
        self.assertAlmostEqual(diameter, 14.)

    def testReferenceMetricsRespectPartialVisibility(self):
        """Partial arcs get boundary residuals but no claimed full-diameter reference."""
        ellipse, diameter = refit(self.x, self.y, self.confidence, .4)
        points = np.column_stack((self.x, self.y)).tolist()
        annotation = dict(visibility="visible", boundary_points=points, full_boundary=False)
        partial = manualMetrics(ellipse, diameter, annotation)
        self.assertLess(partial["reference_boundary_median_error_px"], 1e-6)
        self.assertIsNone(partial["reference_diameter_error_px"])
        full = manualMetrics(ellipse, diameter, {**annotation, "full_boundary": True})
        self.assertLess(full["reference_center_error_px"], 1e-6)
        self.assertLess(full["reference_diameter_error_px"], 1e-6)

    def fixture(self, root):
        """Write a two-frame review with one analytic ellipse and one closed control."""
        bundle, review = root/"bundle", root/"review"
        bundle.mkdir()
        review.mkdir()
        ellipse, diameter = refit(self.x, self.y, self.confidence, .4)
        empty = dict(center=[0., 0.], axes=[0., 0.], angle=0.)
        data = dict(dlc_kpts_x=np.tile(self.x, (2, 1)), dlc_kpts_y=np.tile(self.y, (2, 1)),
                    dlc_confidence=np.stack([self.confidence, np.full(16, .1)]),
                    ellipse=np.array([ellipse, empty], dtype=object), diameter=np.array([diameter, 0.]))
        np.savez(bundle/"dlc_annotation.npz", **data)
        manifest = dict(model_id="pytorch-pupil-v1")
        (bundle/"manifest.json").write_text(json.dumps(manifest))
        hashes = {}
        for frame in (0, 1):
            name = f"frame-{frame:06d}.png"
            Image.new("RGB", (640, 308), "grey").save(review/name)
            hashes[name] = sha256File(review/name)
        report = dict(npz_sha256=sha256File(bundle/"dlc_annotation.npz"), extraction_manifest=manifest,
                      source_sha256="test-source", artifacts_sha256=hashes,
                      samples=[dict(frame=n, category="test") for n in (0, 1)])
        (review/"review.json").write_text(json.dumps(report))
        annotations = dict(source_sha256="test-source", frames=[dict(frame=1, visibility="closed")])
        (root/"annotations.json").write_text(json.dumps(annotations))
        return SimpleNamespace(bundle=bundle, review=review, output=root/"output",
                               annotations=root/"annotations.json", cutoffs=[.4, .3, .2]), data, report

    def testCompleteComparisonAndArtifactHashes(self):
        """The gallery records closed controls, identical sampling and auditable outputs."""
        with tempfile.TemporaryDirectory() as directory:
            args, _, _ = self.fixture(Path(directory))
            result = run(args)
            self.assertEqual([s["positive_fits"] for s in result["summary"]], [1, 1, 1])
            self.assertEqual([s["closed_controls_with_fit"] for s in result["summary"]], [0, 0, 0])
            for name, digest in result["artifacts_sha256"].items():
                self.assertEqual(sha256File(args.output/name), digest)

    def testReplacedPixelsAreRejected(self):
        """A modified raw frame cannot silently enter the comparison."""
        with tempfile.TemporaryDirectory() as directory:
            args, _, _ = self.fixture(Path(directory))
            Image.new("RGB", (640, 308), "red").save(args.review/"frame-000000.png")
            with self.assertRaisesRegex(ValueError, "frame hash mismatch"):
                run(args)

    def testBaselineMismatchIsRejected(self):
        """Even hash-consistent inputs must reproduce the original 0.4 geometry."""
        with tempfile.TemporaryDirectory() as directory:
            args, data, review = self.fixture(Path(directory))
            data["diameter"][0] += 5
            np.savez(args.bundle/"dlc_annotation.npz", **data)
            review["npz_sha256"] = sha256File(args.bundle/"dlc_annotation.npz")
            (args.review/"review.json").write_text(json.dumps(review))
            with self.assertRaisesRegex(ValueError, "Baseline 0.4 failed"):
                run(args)

    def testAllRejectedSampleStillProducesGallery(self):
        """A fully closed/rejected sample has no maximum diameter but remains reviewable."""
        with tempfile.TemporaryDirectory() as directory:
            args, data, review = self.fixture(Path(directory))
            data["dlc_confidence"][:] = .1
            data["ellipse"][0] = dict(center=[0., 0.], axes=[0., 0.], angle=0.)
            data["diameter"][:] = 0.
            np.savez(args.bundle/"dlc_annotation.npz", **data)
            review["npz_sha256"] = sha256File(args.bundle/"dlc_annotation.npz")
            (args.review/"review.json").write_text(json.dumps(review))
            result = run(args)
            self.assertTrue(all(s["maximum_sample_diameter_px"] is None for s in result["summary"]))
            self.assertIn("no fits", (args.output/"index.html").read_text())

    def testNewPointThreeBundleUsesRecordedBaseline(self):
        """A .3 export remains comparable when its .4 replay deliberately has no fit."""
        with tempfile.TemporaryDirectory() as directory:
            args, data, review = self.fixture(Path(directory))
            data["dlc_confidence"][0] = .35
            np.savez(args.bundle/"dlc_annotation.npz", **data)
            manifest = {"model_id": "pytorch-pupil-v1", "extraction_config": {
                "pupil_fit": {"keypoint_confidence_cutoff": .3}}}
            (args.bundle/"manifest.json").write_text(json.dumps(manifest))
            review["extraction_manifest"] = manifest
            review["npz_sha256"] = sha256File(args.bundle/"dlc_annotation.npz")
            (args.review/"review.json").write_text(json.dumps(review))
            result = run(args)
            self.assertEqual(result["baseline_cutoff"], .3)
            self.assertEqual([s["positive_fits"] for s in result["summary"]], [0, 1, 1])


if __name__ == "__main__":
    unittest.main()
