"""Validate scaling plans and reports without a cluster, models, or CUDA."""

import argparse
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks import benchmark_parallel as parallel
from pylidsPipeline.bundle import buildQc, sha256File, writeJsonAtomic


class ParallelBenchmarkTests(unittest.TestCase):
    """Exercise real archive/QC/hash comparisons and GPU assignment checks."""

    def setUp(self):
        """Create a small complete plan and fresh two-frame trials for both phases."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        participants = ["300", "301", "302", "303"]
        metadata = {"frame_count": 2, "frame_width": 192, "frame_height": 192}
        self.plan = {
            "participants": participants, "devices": [{"uuid": f"GPU-{i}"} for i in range(4)],
            "hostname": "gpu-test", "container_sha256": "image",
            "extractor_release": {"source_fingerprint": "git:test"},
            "batch_size": 8, "threads": 8, "frames": 2, "start_frame": 0, "seed": 42,
            "sources": {p: {eye: {**metadata, "size_bytes": 10, "modified_time_ns": 20}
                             for eye in ("eye0", "eye1")} for p in participants},
        }
        writeJsonAtomic(self.plan, self.root / "plan.json")
        for phase, duration in (("sequential", 40), ("parallel", 10)):
            writeJsonAtomic({"start_epoch_seconds": 100, "end_epoch_seconds": 100 + duration},
                            self.root / phase / "timing.json")
            for index, participant in enumerate(participants):
                self.writeTrial(phase, participant, 0 if phase == "sequential" else index,
                                metadata)

    def writeTrial(self, phase, participant, gpuIndex, metadata):
        """Write genuine numeric/object NPZ files and their matching QC/manifests."""
        folder = self.root / phase / participant
        bundles = []
        for eyeId, eye in enumerate(("eye0", "eye1")):
            for feature in ("eyelid", "pupil"):
                relative = f"{participant}/{eye}/{feature}"
                bundle = folder / "exports" / relative
                bundle.mkdir(parents=True)
                data = {
                    "dlc_kpts_x": np.ones((2, 4)), "dlc_kpts_y": np.ones((2, 4)),
                    "dlc_confidence": np.full((2, 4), .9), "id": np.full(2, eyeId),
                }
                if feature == "eyelid":
                    data.update({key: np.ones((2, 3)) for key in
                                 ("eyelid_x", "eyelid_up_y", "eyelid_lo_y")})
                else:
                    data.update({
                        "ellipse": np.array([{"center": [1., 2.], "axes": [4., 6.],
                                              "angle": 0.} for _ in range(2)], dtype=object),
                        "confidence": np.full(2, .9), "norm_pos": np.ones((2, 2)),
                        "diameter": np.full(2, 5.),
                    })
                np.savez(bundle / "dlc_annotation.npz", **data)
                writeJsonAtomic(buildQc(data, feature), bundle / "qc.json")
                manifest = {
                    "reused": False, "npz_sha256": sha256File(bundle / "dlc_annotation.npz"),
                    "qc_sha256": sha256File(bundle / "qc.json"),
                    "extractor_release": self.plan["extractor_release"],
                    "extraction_config": {"test_start_frame": 0, "test_duration_frames": 2,
                                          "batch_size": 8},
                    "input_video_identity": {"size_bytes": 10, "modified_time_ns": 20},
                    "source_video": metadata, "analysis_video": metadata,
                    "model_id": feature, "pylids_source": "test",
                    "deeplabcut_version": "test", "torch_version": "test",
                    "numpy_version": "test", "opencv_version": "test",
                }
                writeJsonAtomic(manifest, bundle / "manifest.json")
                bundles.append(relative)
        summary = {key: self.plan[key] for key in
                   ("frames", "start_frame", "seed", "container_sha256", "extractor_release",
                    "batch_size", "threads", "hostname")}
        summary.update({
            "status": "complete", "device": "cuda", "cuda_kernel_result": 2,
            "gpu_uuid": f"GPU-{gpuIndex}", "bundles": bundles,
            "runners": [{"device": "cuda:0", "model_device": "cuda:0", "batch_size": 8}]*4,
            "extraction_seconds": 5, "initialization_seconds": 1,
            "process_cpu_seconds": 2, "process_peak_rss_bytes": 1000,
            "gpu_peak_allocated_bytes": 100, "gpu_peak_reserved_bytes": 200,
            "stage_seconds": {}, "cudnn_benchmark": False, "cudnn_deterministic": False,
            "cudnn_allow_tf32": True, "matmul_allow_tf32": False,
            "float32_matmul_precision": "highest",
        })
        writeJsonAtomic(summary, folder / "summary.json")

    def test_complete_report_audits_all_participants_and_computes_scaling(self):
        """Fresh matching artifacts yield measured phase throughput and numeric equality."""
        report = parallel.collectResults(self.root)
        self.assertEqual(report["throughput_speedup"], 4)
        self.assertEqual(report["four_gpu_scaling_efficiency"], 1)
        self.assertEqual(report["phases"]["parallel"]["eye_frames_per_second_both_models"], 1.6)
        self.assertTrue(report["all_numeric_values_equal"])
        self.assertEqual(report["nonfinite_pattern_changes"], 0)
        self.assertEqual(len(report["comparisons"]), 4)

    def test_wrong_physical_gpu_is_rejected(self):
        """Two concurrent workers cannot silently share the same physical device."""
        summaryPath = self.root / "parallel/301/summary.json"
        summary = json.loads(summaryPath.read_text())
        summary["gpu_uuid"] = "GPU-0"
        writeJsonAtomic(summary, summaryPath)
        with self.assertRaisesRegex(ValueError, "wrong physical GPU"):
            parallel.collectResults(self.root)

    def test_changed_source_or_corrupt_bundle_is_rejected(self):
        """Source fingerprints and artifact hashes are required evidence, not labels."""
        path = self.root / "parallel/300/summary.json"
        summary = json.loads(path.read_text())
        summary["extractor_release"] = {"source_fingerprint": "changed"}
        writeJsonAtomic(summary, path)
        with self.assertRaisesRegex(ValueError, "different extractor_release"):
            parallel.collectResults(self.root)
        summary["extractor_release"] = self.plan["extractor_release"]
        writeJsonAtomic(summary, path)
        (self.root / "parallel/300/exports/300/eye0/pupil/qc.json").write_text("altered")
        with self.assertRaisesRegex(ValueError, "Invalid qc.json hash"):
            parallel.collectResults(self.root)

    def test_source_identity_must_match_the_plan(self):
        """A source replaced between preflight and inference cannot pass the report."""
        path = self.root / "parallel/300/exports/300/eye0/pupil/manifest.json"
        manifest = json.loads(path.read_text())
        manifest["input_video_identity"]["size_bytes"] = 11
        writeJsonAtomic(manifest, path)
        with self.assertRaisesRegex(ValueError, "Source identity changed"):
            parallel.collectResults(self.root)

    def test_equal_fit_counts_do_not_hide_changed_failed_frames(self):
        """Swapping the failed frame preserves counts but must change the validity mask."""
        for phase, frame in (("sequential", 0), ("parallel", 1)):
            folder = self.root / phase / "300/exports/300/eye0/pupil"
            with np.load(folder / "dlc_annotation.npz", allow_pickle=True) as archive:
                data = {key: archive[key] for key in archive.files}
            data["ellipse"][frame]["axes"] = [0., 0.]
            data["diameter"][frame] = 0.
            np.savez(folder / "dlc_annotation.npz", **data)
            writeJsonAtomic(buildQc(data, "pupil"), folder / "qc.json")
            manifest = json.loads((folder / "manifest.json").read_text())
            manifest["npz_sha256"] = sha256File(folder / "dlc_annotation.npz")
            manifest["qc_sha256"] = sha256File(folder / "qc.json")
            writeJsonAtomic(manifest, folder / "manifest.json")
        report = parallel.collectResults(self.root)
        self.assertEqual(report["valid_fit_frame_changes"], 2)
        self.assertFalse(report["all_numeric_values_equal"])

    def test_saved_qc_must_match_the_actual_arrays(self):
        """A QC file with a valid hash but incorrect counts cannot pass comparison."""
        folder = self.root / "parallel/300/exports/300/eye0/pupil"
        qc = json.loads((folder / "qc.json").read_text())
        qc["low_confidence_frame_count"] = 2
        writeJsonAtomic(qc, folder / "qc.json")
        manifest = json.loads((folder / "manifest.json").read_text())
        manifest["qc_sha256"] = sha256File(folder / "qc.json")
        writeJsonAtomic(manifest, folder / "manifest.json")
        with self.assertRaisesRegex(ValueError, "QC does not match exported arrays"):
            parallel.collectResults(self.root)

    def test_plan_checks_real_devices_and_cpu_budget(self):
        """Preflight exercises four kernels and refuses an inadequate CPU allocation."""
        fakeCuda = SimpleNamespace(
            is_available=lambda: True, device_count=lambda: 4,
            synchronize=lambda index: None,
            get_device_properties=lambda index: SimpleNamespace(uuid=f"GPU-{index}"),
        )
        fakeTorch = SimpleNamespace(cuda=fakeCuda, ones=lambda count, device: np.ones(count))
        args = argparse.Namespace(
            participants=self.plan["participants"], gpus=["0", "1", "2", "3"],
            threads=8, frames=2, start_frame=0, batch_size=8, seed=42,
            data_folder=self.root, output_folder=self.root / "new-plan", phase_order="parallel-first",
        )
        source = self.root / "source.mp4"
        source.write_bytes(b"video")
        eyes = [SimpleNamespace(videoPath=source, eyeId=eye) for eye in ("eye0", "eye1")]
        with (
            patch.dict("sys.modules", {"torch": fakeTorch}),
            patch.dict(os.environ, {"SLURM_CPUS_PER_TASK": "32", "GLARE_CONTAINER_SHA256": "image"}),
            patch.object(parallel, "getExtractorProvenance", return_value=self.plan["extractor_release"]),
            patch.object(parallel, "discoverEyeVideos", return_value=eyes),
            patch.object(parallel, "videoMetadata", return_value=self.plan["sources"]["300"]["eye0"]),
            redirect_stdout(io.StringIO()),
        ):
            parallel.buildPlan(args)
            plan = json.loads((args.output_folder / "plan.json").read_text())
            self.assertEqual(plan["phase_order"], ["parallel", "sequential"])
            with patch.dict(os.environ, {"SLURM_CPUS_PER_TASK": "16"}):
                with self.assertRaisesRegex(ValueError, "CPU thread budgets"):
                    parallel.buildPlan(args)
            fakeCuda.get_device_properties = lambda index: SimpleNamespace(uuid="same")
            with self.assertRaisesRegex(RuntimeError, "distinct physical GPU"):
                parallel.buildPlan(args)


if __name__ == "__main__":
    unittest.main()
