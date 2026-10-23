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
        output = {
            "dlc_kpts_x": np.ones((2, 4)), "dlc_kpts_y": np.ones((2, 4)),
            "dlc_confidence": np.full((2, 4), 0.9),
            "id": np.full(2, options["eye_id"]),
        }
        if "eyelid" in options["model_name"]:
            output.update({name: np.ones((2, 3)) for name in
                           ("eyelid_up_y", "eyelid_lo_y", "eyelid_x")})
        else:
            output.update({
                "ellipse": np.array([{"center": [1., 2.], "axes": [4., 6.],
                                      "angle": 0.}] * 2, dtype=object),
                "confidence": np.full(2, .9), "norm_pos": np.ones((2, 2)),
                "diameter": np.full(2, 5.),
            })
        np.savez(Path(options["dest_folder"]) / "dlc_annotation.npz", **output)
        return output

    def runTrial(self, name, batchSize=8, device="cpu"):
        """Run the full benchmark on fake models while preserving real bundle validation."""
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
            patch("pylidsPipeline.bundle.videoMetadata", return_value=self.metadata),
            patch("pylidsPipeline.extraction.videoMetadata", return_value=self.metadata),
            patch("pylidsPipeline.bundle.ffmpegVersion", return_value="test"),
            redirect_stdout(io.StringIO()),
        ):
            benchmark.main([
                "run", "--data-folder", str(self.participant), "--output-folder", str(folder),
                "--device", device, "--threads", "2", "--frames", "2",
                "--batch-size", str(batchSize),
            ])
        return folder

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
        data["ellipse"][0]["center"][0] = 2.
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
