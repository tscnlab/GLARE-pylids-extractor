"""Verify benchmark device enforcement, fresh extraction, and artifact comparison."""

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from benchmarks import benchmark_pylids as benchmark
# Load these modules before patch.dict snapshots sys.modules, so repeated fake
# trials retain the same module objects that their scoped patches target.
from pylidsPipeline import batch, extraction
from pylidsPipeline.bundle import buildQc, sha256File, writeJsonAtomic


class BenchmarkTests(unittest.TestCase):
    """Exercise the real bundle pipeline with lightweight fake neural-network APIs."""

    def setUp(self):
        """Create a two-frame eye pair and CPU runner doubles without importing DLC."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.participant = self.root / "300"
        self.participant.mkdir()
        for eye in ("eye0", "eye1"):
            (self.participant / f"{eye}.mp4").write_bytes(eye.encode())
        self.device = "cpu"
        self.analyzeOptions = []
        self.metadata = {"frame_count": 2, "frame_width": 192, "frame_height": 192}
        self.frameCounts = (2, 2)
        self.torch = SimpleNamespace(
            __version__="test", version=SimpleNamespace(cuda=None),
            manual_seed=Mock(), set_num_threads=Mock(), set_num_interop_threads=Mock(),
            get_num_threads=lambda: 2, get_float32_matmul_precision=lambda: "highest",
            backends=SimpleNamespace(
                cudnn=SimpleNamespace(benchmark=False, deterministic=False, allow_tf32=True),
                cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False)),
            ),
        )
        self.dlcVideos = SimpleNamespace(
            utils=SimpleNamespace(get_pose_inference_runner=self.runner),
            video_inference=lambda *args: None,
        )
        self.implementation = SimpleNamespace(
            fit_pupil=Mock(),
            deeplabcut=SimpleNamespace(analyze_videos=self.analyzeVideos),
            dlc_estimate_kpts=self.keypoints,
        )
        self.pylids = SimpleNamespace(analyze_video=self.analyzePylids)

    def runner(self, **options):
        """Return a runner whose effective device can deliberately violate the request."""
        return SimpleNamespace(
            model=SimpleNamespace(parameters=lambda: iter([
                SimpleNamespace(device=self.device),
            ])),
            device=self.device, batch_size=options["batch_size"], snapshot_path="model.pt",
        )

    def analyzeVideos(self, **options):
        """Use the current patched runner and video entry points, like pinned DLC."""
        self.analyzeOptions.append(options)
        runner = self.dlcVideos.utils.get_pose_inference_runner(
            batch_size=options["batchsize"],
        )
        self.dlcVideos.video_inference(runner)

    def keypoints(self, batchSize):
        """Delegate to the generic DLC entry point that receives the device override."""
        self.implementation.deeplabcut.analyze_videos(batchsize=batchSize)

    def analyzePylids(self, **options):
        """Generate actual valid NPZ files after traversing the timed DLC seam."""
        self.implementation.dlc_estimate_kpts(options["batch_sz"])
        frameCount = self.frameCounts[options["eye_id"]]
        output = {
            "dlc_kpts_x": np.ones((frameCount, 4)), "dlc_kpts_y": np.ones((frameCount, 4)),
            "dlc_confidence": np.full((frameCount, 4), 0.9),
            "id": np.full(frameCount, options["eye_id"]),
        }
        if "eyelid" in options["model_name"]:
            output.update({name: np.ones((frameCount, 3)) for name in
                           ("eyelid_up_y", "eyelid_lo_y", "eyelid_x")})
        else:
            output.update({
                "ellipse": np.array([{"center": [1., 2.], "axes": [4., 6.],
                                      "angle": 0.} for _ in range(frameCount)], dtype=object),
                "confidence": np.full(frameCount, .9), "norm_pos": np.ones((frameCount, 2)),
                "diameter": np.full(frameCount, 5.),
            })
        np.savez(Path(options["dest_folder"]) / "dlc_annotation.npz", **output)
        return output

    def videoMetadata(self, path):
        """Return metadata matching each fake eye's potentially different full length."""
        return {**self.metadata, "frame_count": self.frameCounts[int(Path(path).stem[-1])]}

    def runTrial(self, name, batchSize=8, device="cpu", frames=2):
        """Run the full benchmark on fake models while preserving real bundle validation."""
        for eye, count in zip(("eye0", "eye1"), self.frameCounts):
            np.save(self.participant / (eye + "_timestamps.npy"), np.arange(count) / 120 + 1000)
        (self.participant / "info.player.json").write_text(json.dumps({"start_time_system_s": 2000, "start_time_synced_s": 1000}))
        folder = self.root / name
        provenance = {"git_commit": "test", "source_fingerprint": "test"}
        modules = {
            "torch": self.torch, "pylids": self.pylids,
            "cv2": SimpleNamespace(setNumThreads=Mock()),
            "pylids.pylids": self.implementation,
            "deeplabcut.pose_estimation_pytorch.apis.videos": self.dlcVideos,
        }
        with (
            patch.dict(os.environ, {"SLURM_CPUS_PER_TASK": "2"}),
            patch.dict("sys.modules", modules),
            patch("pylidsPipeline.provenance.getExtractorProvenance", return_value=provenance),
            patch("pylidsPipeline.batch.getExtractorProvenance", return_value=provenance),
            patch("pylidsPipeline.batch.prepareAnalysisVideo",
                  side_effect=lambda **options: options["sourceVideo"]),
            patch("pylidsPipeline.bundle.videoMetadata", side_effect=self.videoMetadata),
            patch("pylidsPipeline.extraction.videoMetadata", side_effect=self.videoMetadata),
            patch("pylidsPipeline.bundle.ffmpegVersion", return_value="test"),
            redirect_stdout(io.StringIO()),
        ):
            benchmark.main([
                "run", "--data-folder", str(self.participant), "--output-folder", str(folder),
                "--device", device, "--threads", "2", "--frames", str(frames),
                "--batch-size", str(batchSize),
            ])
        return folder

    def test_full_pilot_hashes_sources_and_preserves_unequal_eye_lengths(self):
        """Full mode runs each eye to its own end, without clipping to a common count."""
        self.frameCounts = (2, 3)
        folder = self.runTrial("full", frames=0)
        summary, bundles = benchmark.auditTrial(folder)
        self.assertIsNone(summary["frames"])
        self.assertEqual(summary["eye_frames"], 5)
        for relative, (manifest, qc) in bundles.items():
            eye = relative.split("/")[1]
            self.assertEqual(qc["frame_count"], self.frameCounts[int(eye[-1])])
            self.assertIsNone(manifest["extraction_config"]["test_duration_frames"])
            self.assertEqual(manifest["input_video_identity"]["sha256_scope"], "full_file")
            self.assertEqual(manifest["input_video_sha256"],
                             sha256File(self.participant / f"{eye}.mp4"))
        # Both features must cover the complete source, not a truncated analysis video.
        path = folder / "summary.json"
        summary["source_videos"]["eye1"]["frame_count"] = 4
        writeJsonAtomic(summary, path)
        with self.assertRaisesRegex(ValueError, "Unexpected frame coverage"):
            benchmark.auditTrial(folder)

    def test_full_mode_requires_zero_start_frame(self):
        """A partial tail cannot be labeled a full-length pilot."""
        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
            benchmark.main(["run", "--data-folder", str(self.participant),
                            "--output-folder", str(self.root / "invalid"),
                            "--device", "cpu", "--frames", "0", "--start-frame", "1"])

    def test_fresh_trial_records_real_settings_and_disjoint_stage_times(self):
        """Four model calls receive explicit CPU/batch settings and produce audited bundles."""
        original = self.implementation.deeplabcut.analyze_videos
        folder = self.runTrial("trial")
        summary, bundles = benchmark.auditTrial(folder)
        self.assertEqual(len(bundles), 4)
        self.assertEqual(len(self.analyzeOptions), 4)
        self.assertTrue(all(options["device"] == "cpu" for options in self.analyzeOptions))
        self.assertTrue(all(runner["batch_size"] == 8 for runner in summary["runners"]))
        self.assertAlmostEqual(sum(summary["stage_seconds"].values()),
                               summary["extraction_seconds"])
        self.assertEqual(self.implementation.deeplabcut.analyze_videos, original)
        with self.assertRaises(FileExistsError):
            self.runTrial("trial")

    def test_effective_device_mismatch_fails_and_restores_instrumentation(self):
        """A runner on another device cannot be reported as a successful CPU benchmark."""
        original = self.pylids.analyze_video
        self.device = "cuda:0"
        with self.assertRaisesRegex(RuntimeError, "DLC settings differ"):
            self.runTrial("wrong-device")
        summary = json.loads((self.root / "wrong-device" / "summary.json").read_text())
        self.assertEqual(summary["status"], "failed")
        self.assertEqual(self.pylids.analyze_video, original)

    def test_unavailable_cuda_is_not_timed_as_cpu(self):
        """A failed CUDA preflight records failure before any model pass is started."""
        self.torch.cuda = SimpleNamespace(is_available=lambda: False)
        with self.assertRaisesRegex(RuntimeError, "CPU fallback refused"):
            self.runTrial("no-cuda", device="cuda")
        summary = json.loads((self.root / "no-cuda" / "summary.json").read_text())
        self.assertEqual(summary["status"], "failed")
        self.assertEqual(self.analyzeOptions, [])

    def test_comparison_catches_numeric_and_missing_pattern_changes(self):
        """Different batch sizes can be compared; pupil geometry and NaNs are included."""
        reference = self.runTrial("reference")
        candidate = self.runTrial("candidate", batchSize=16)
        bundle = candidate / "exports" / "300" / "eye0" / "pupil"
        with np.load(bundle / "dlc_annotation.npz", allow_pickle=True) as archive:
            data = {name: archive[name] for name in archive.files}
        data["ellipse_center"][0, 0] = 2.
        data["dlc_kpts_x"][0, 0] = np.nan
        np.savez(bundle / "dlc_annotation.npz", **data)
        writeJsonAtomic(buildQc(data, "pupil"), bundle / "qc.json")
        manifest = json.loads((bundle / "manifest.json").read_text())
        manifest["npz_sha256"] = sha256File(bundle / "dlc_annotation.npz")
        manifest["qc_sha256"] = sha256File(bundle / "qc.json")
        (bundle / "manifest.json").write_text(json.dumps(manifest))
        report = self.root / "comparison.json"
        with redirect_stdout(io.StringIO()):
            benchmark.main(["compare", "--reference", str(reference),
                            "--candidate", str(candidate), "--output", str(report)])
        changes = json.loads(report.read_text())["comparisons"]["300/eye0/pupil"]["arrays"]
        self.assertGreater(changes["ellipse.center"]["max_absolute_difference"], 0)
        self.assertEqual(changes["dlc_kpts_x"]["nonfinite_pattern_changes"], 1)
        (bundle / "qc.json").write_text("tampered")
        with self.assertRaisesRegex(ValueError, "Invalid qc.json hash"):
            benchmark.auditTrial(candidate)

    def test_thread_budget_is_enforced_before_imports(self):
        """A worker cannot configure more native threads than its Slurm allocation."""
        with patch.dict(os.environ, {"SLURM_CPUS_PER_TASK": "2"}):
            with self.assertRaisesRegex(ValueError, "exceeds"):
                benchmark.configureThreads(3)


if __name__ == "__main__":
    unittest.main()
