"""Exercise production scheduling, audited reuse and failures without CUDA/models."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from pylidsPipeline import production
from pylidsPipeline.bundle import sha256File
from pylidsPipeline.pupil import fitPupilFrame
from pylidsPipeline.runtime import executionPolicy


shellToolDouble = r'''#!/usr/bin/env python3
"""Emulate external cluster commands while running the real shell control flow."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

name, args = Path(sys.argv[0]).name, sys.argv[1:]
if name == "flock":
    raise SystemExit(0)
if name == "sha256sum":
    print(hashlib.sha256(Path(args[0]).read_bytes()).hexdigest(), args[0])
elif name == "awk":
    print("0,0,0")
elif name == "nvidia-smi":
    print("fake GPU inventory/sample")
elif name == "srun":
    with open(os.environ["TOOL_LOG"], "a") as log:
        log.write(json.dumps({"tool": name, "args": args})+"\n")
    while args and args[0].startswith("--"):
        args.pop(0)
    raise SystemExit(subprocess.call(args))
elif name == "apptainer":
    bindings = {}
    args.pop(0)
    while args[0].startswith("--"):
        option = args.pop(0)
        if option == "--bind":
            host, container, *_ = args.pop(0).split(":")
            bindings[container] = Path(host)
    args.pop(0)  # image
    if args[0] == "cp":
        (bindings["/work"]/"model-cache").mkdir()
        raise SystemExit(0)
    args = args[2:]  # interpreter and entry point
    phase = next(item for item in args if item in {"plan", "lane", "report"})
    record = {"tool": "entry", "phase": phase, "args": args,
              "gpu": os.environ.get("APPTAINERENV_CUDA_VISIBLE_DEVICES")}
    descriptor = os.open(os.environ["TOOL_LOG"], os.O_WRONLY|os.O_CREAT|os.O_APPEND, 0o600)
    os.write(descriptor, (json.dumps(record)+"\n").encode())
    os.close(descriptor)
    if phase == "plan":
        run = "run-test-"+uuid.uuid4().hex[:8]
        (bindings["/exports"]/".runs"/run).mkdir(parents=True)
        print(run)
    elif phase == "lane" and record["gpu"] == os.environ.get("FAIL_GPU"):
        raise SystemExit(7)
'''


class ShellLauncherTests(unittest.TestCase):
    """Run the actual launcher through external-command doubles, including failure cleanup."""

    def test_shell_dispatches_private_gpu_lanes_reports_failures_and_resumes(self):
        """All lanes are waited on, a failed lane makes the job fail, and reporting still runs."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            binary = root/"bin"
            binary.mkdir()
            for name in ("srun", "apptainer", "flock", "sha256sum", "nvidia-smi", "awk"):
                path = binary/name
                path.write_text(shellToolDouble)
                path.chmod(0o755)
            image, data, scratch, output = root/"image.sif", root/"data", root/"scratch", root/"output"
            image.write_bytes(b"image")
            data.mkdir()
            scratch.mkdir()
            toolLog = root/"tools.jsonl"
            environment = {**os.environ, "PATH": str(binary)+os.pathsep+os.environ["PATH"],
                           "DATA_ROOT": str(data), "CONTAINER_IMAGE": str(image), "OUTPUT_ROOT": str(output),
                           "SLURM_JOB_ID": "test", "SLURM_CPUS_PER_TASK": "16", "SLURM_JOB_NUM_NODES": "1",
                           "SLURM_MEM_PER_NODE": "65536", "WORKERS": "2", "THREADS": "8", "GPU_IDS": "0,1",
                           "WORKER_MEM_GB": "32", "TMPDIR": str(scratch), "SLURM_TMPDIR": str(scratch),
                           "TOOL_LOG": str(toolLog), "FAIL_GPU": "1", "RESUME": "0"}
            script = Path(__file__).resolve().parents[1]/"run.sh"
            failed = subprocess.run(["bash", str(script)], env=environment, capture_output=True, text=True)
            self.assertEqual(failed.returncode, 1, failed.stderr)
            records = [json.loads(line) for line in toolLog.read_text().splitlines()]
            lanes = [item for item in records if item.get("phase") == "lane"]
            self.assertEqual(sorted(item["gpu"] for item in lanes), ["0", "1"])
            self.assertEqual(len([item for item in records if item.get("phase") == "report"]), 1)
            self.assertTrue(all("--mem=32G" in item["args"] for item in records
                                if item["tool"] == "srun" and "lane" in item["args"]))
            self.assertFalse(list(scratch.iterdir()))
            resumed = subprocess.run(["bash", str(script)], env={**environment, "RESUME": "1", "FAIL_GPU": "none"},
                                     capture_output=True, text=True)
            self.assertEqual(resumed.returncode, 0, resumed.stderr)
            records = [json.loads(line) for line in toolLog.read_text().splitlines()]
            plans = [item for item in records if item.get("phase") == "plan"]
            self.assertIn("--resume", plans[-1]["args"])
            self.assertEqual(len(list((output/".runs").iterdir())), 2)
            self.assertFalse(list(scratch.iterdir()))


class ProductionTests(unittest.TestCase):
    """Verify real bundles and queue semantics through lightweight neural API doubles."""

    def setUp(self):
        """Create a synthetic two-participant cohort and pinned-API inference doubles."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.data, self.output = self.root/"data", self.root/"output"
        for participant in ("300", "301"):
            (self.data/participant).mkdir(parents=True)
            for eye in ("eye0", "eye1"):
                (self.data/participant/f"{eye}.mp4").write_bytes(eye.encode())
        self.provenance = {"working_tree_dirty": False, "git_commit": "test", "version": "0.1.2",
                           "source_fingerprint": "git:test", "version_tag": None, "uv_lock_sha256": "lock"}
        self.args = SimpleNamespace(
            data_folder=self.data, output_folder=self.output, participants=None, expected_participants=2,
            workers=1, threads=8, batch_size=8, frames=0, seed=20261022,
            container_sha256="a"*64, pupil_keypoint_cutoff=0.3, gpus=["0"],
            require_release=False, resume=False,
        )
        self.policy = executionPolicy(8, 20261022, "a"*64)
        self.runtime = {"gpu_uuid": "GPU-test", "policy": self.policy}
        self.calls, self.devices = [], []
        self.preparedCounts = {}
        self.runnerDevice, self.runnerBatch, self.failPupil = "cuda:0", 8, False
        checkpoint = self.root/"model.pt"
        checkpoint.write_bytes(b"model weights")
        self.runner = lambda **kwargs: SimpleNamespace(
            device=self.runnerDevice, batch_size=self.runnerBatch, snapshot_path=checkpoint,
            model=SimpleNamespace(parameters=lambda: iter([SimpleNamespace(device=self.runnerDevice)])),
        )
        self.videos = SimpleNamespace(utils=SimpleNamespace(get_pose_inference_runner=self.runner))

        def analyzeVideos(**options):
            """Follow the DLC call seam used by the pinned Pylids implementation."""
            self.devices.append(options["device"])
            self.videos.utils.get_pose_inference_runner(batch_size=options["batchsize"])

        self.implementation = SimpleNamespace(
            deeplabcut=SimpleNamespace(analyze_videos=analyzeVideos),
            fit_pupil=lambda x, y, confidence, p_cutoff=0.4: fitPupilFrame(x, y, confidence, p_cutoff),
        )

        def analyzePylids(**options):
            """Generate genuine NPZs with unequal eye lengths and borderline pupil points."""
            self.calls.append(options)
            self.implementation.deeplabcut.analyze_videos(batchsize=options["batch_sz"])
            pupil = "pupil" in options["model_name"]
            if pupil and self.failPupil:
                raise RuntimeError("simulated model failure")
            count = self.preparedCounts.get(options["eye_vid"], options["eye_id"]+2)
            points = 16 if pupil else 32
            angles = np.linspace(0, 2*np.pi, points, endpoint=False)
            x, y = np.tile(50+20*np.cos(angles), (count, 1)), np.tile(40+10*np.sin(angles), (count, 1))
            confidence = np.full((count, points), .35)
            data = {"dlc_kpts_x": x, "dlc_kpts_y": y, "dlc_confidence": confidence,
                    "id": np.full(count, options["eye_id"])}
            if pupil:
                ellipse, diameter = self.implementation.fit_pupil(x[0], y[0], confidence[0])
                data.update(ellipse=np.array([ellipse]*count, dtype=object), diameter=np.full(count, diameter),
                            confidence=confidence.mean(axis=1), norm_pos=np.tile(np.array(ellipse["center"])/[192, 192], (count, 1)))
            else:
                data.update({name: np.ones((count, 100)) for name in ("eyelid_x", "eyelid_up_y", "eyelid_lo_y")})
            np.savez(Path(options["dest_folder"])/"dlc_annotation.npz", **data)
            return data

        self.pylids = SimpleNamespace(analyze_video=analyzePylids)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(os.environ, {"SLURM_CPUS_PER_TASK": "32"}))
        for target in ("production", "batch", "extraction"):
            self.stack.enter_context(patch(f"pylidsPipeline.{target}.getExtractorProvenance", return_value=self.provenance))
        self.stack.enter_context(patch.dict("sys.modules", {
            "pylids": self.pylids, "pylids.pylids": self.implementation,
            "deeplabcut.pose_estimation_pytorch.apis.videos": self.videos,
            "torch": SimpleNamespace(cuda=SimpleNamespace(max_memory_allocated=lambda gpu: 123,
                                                           max_memory_reserved=lambda gpu: 456),
                                     get_num_threads=lambda: 8, get_num_interop_threads=lambda: 1,
                                     get_float32_matmul_precision=lambda: "highest",
                                     backends=SimpleNamespace(
                                         cudnn=SimpleNamespace(benchmark=False, deterministic=False, allow_tf32=True),
                                         cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False)))),
        }))
        self.initialize = self.stack.enter_context(patch("pylidsPipeline.production.initializeCuda", return_value=self.runtime))
        self.stack.enter_context(patch("pylidsPipeline.extraction._loadPylids", return_value=self.pylids))
        self.stack.enter_context(patch("pylidsPipeline.batch.prepareAnalysisVideo", side_effect=self.prepareVideo))
        self.stack.enter_context(patch("pylidsPipeline.bundle.videoMetadata", side_effect=self.metadata))
        self.stack.enter_context(patch("pylidsPipeline.extraction.videoMetadata", side_effect=self.metadata))

    def metadata(self, path):
        """Report complete two/three-frame sources, never a common clipped length."""
        return {"frame_count": self.preparedCounts.get(str(path), int(Path(path).stem[-1])+2),
                "frame_width": 192, "frame_height": 192}

    def prepareVideo(self, **options):
        """Create a distinct bounded analysis input, while full tests pass the source through."""
        frames = options["testDurationFrames"]
        if frames is None:
            return options["sourceVideo"]
        path = options["workFolder"]/f"{options['eyeId']}.mp4"
        path.write_bytes(b"prepared video")
        self.preparedCounts[str(path)] = frames
        return path

    def participantArgs(self, runId, participant="300"):
        """Return one worker request that shares the immutable plan's paths."""
        return SimpleNamespace(output_folder=self.output, data_folder=self.data, participant=participant,
                               work_folder=self.root/"scratch", lane_index=0, run_id=runId)

    def test_full_extraction_and_resume_preserve_bundles_without_models_or_preparation(self):
        """A complete audited resume skips inference and input rotation entirely."""
        run = production.planRun(self.args)
        production.runParticipant(self.participantArgs(run))
        self.assertEqual(self.devices, ["cuda:0"]*4)
        bundleHashes = {}
        for eye in ("eye0", "eye1"):
            for feature in ("eyelid", "pupil"):
                folder = self.output/"300"/eye/feature
                manifest = production.readJson(folder/"manifest.json")
                self.assertEqual(manifest["analysis_video"]["frame_count"], int(eye[-1])+2)
                self.assertEqual(manifest["execution_runtime"]["runners"][0]["snapshot_sha256"], sha256File(self.root/"model.pt"))
                self.assertEqual(manifest["extraction_config"]["execution"], self.policy)
                if feature == "pupil":
                    self.assertEqual(manifest["extraction_config"]["pupil_fit"]["keypoint_confidence_cutoff"], .3)
                    self.assertEqual(production.readJson(folder/"qc.json")["valid_fit_fraction"], 1)
                bundleHashes[str(folder)] = sha256File(folder/"dlc_annotation.npz")
        self.args.resume = True
        resumed = production.planRun(self.args)
        with patch("pylidsPipeline.batch.prepareAnalysisVideo") as prepare:
            production.runParticipant(self.participantArgs(resumed))
        prepare.assert_not_called()
        self.assertEqual(self.initialize.call_count, 1)
        self.assertEqual(len(self.calls), 4)
        self.assertTrue(production.readJson(self.output/".runs"/resumed/"300.json")["reused"])
        self.assertTrue(all(sha256File(Path(folder)/"dlc_annotation.npz") == digest for folder, digest in bundleHashes.items()))

    def test_failed_participant_resumes_completed_eyelids(self):
        """A pupil failure preserves the two verified eyelid bundles for the next attempt."""
        run = production.planRun(self.args)
        self.failPupil = True
        original = self.implementation.deeplabcut.analyze_videos
        with self.assertRaisesRegex(RuntimeError, "simulated model failure"):
            production.runParticipant(self.participantArgs(run))
        self.assertIs(self.implementation.deeplabcut.analyze_videos, original)
        eyelid = self.output/"300/eye0/eyelid/dlc_annotation.npz"
        digest = sha256File(eyelid)
        self.failPupil, self.args.resume = False, True
        resumed = production.planRun(self.args)
        production.runParticipant(self.participantArgs(resumed))
        self.assertEqual(sha256File(eyelid), digest)
        report = production.readJson(self.output/".runs"/resumed/"300.json")
        self.assertEqual(len(report["reused_bundles"]), 2)
        self.assertEqual(report["status"], "complete")
        self.assertEqual(len(self.calls), 5)

    def test_smoke_exports_record_clipping_and_cannot_be_resumed_as_full_data(self):
        """Bounded smoke exports have explicit partial hash scope and separate cache identity."""
        self.args.frames = 2
        run = production.planRun(self.args)
        production.runParticipant(self.participantArgs(run))
        for manifestPath in (self.output/"300").rglob("manifest.json"):
            manifest = production.readJson(manifestPath)
            self.assertEqual(manifest["analysis_video"]["frame_count"], 2)
            self.assertEqual(manifest["extraction_config"]["test_duration_frames"], 2)
            self.assertIsNone(manifest["input_video_sha256"])
            self.assertEqual(manifest["input_video_identity"]["sha256_scope"], "not_computed_for_short_test")
        self.args.resume, self.args.frames = True, 0
        with self.assertRaisesRegex(ValueError, "Resume inputs, code"):
            production.planRun(self.args)

    def test_resume_detects_modified_source_even_when_stat_is_preserved(self):
        """The full-input hash, not just planned file size/mtime, protects cached outputs."""
        run = production.planRun(self.args)
        production.runParticipant(self.participantArgs(run))
        video = self.data/"300/eye0.mp4"
        stat = video.stat()
        video.write_bytes(b"xxxx")
        os.utime(video, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        self.args.resume = True
        resumed = production.planRun(self.args)
        with self.assertRaisesRegex(ValueError, "incomplete, changed or mismatched"):
            production.runParticipant(self.participantArgs(resumed))

    def test_changed_or_truncated_bundle_cannot_be_reused(self):
        """CRC/hash and source coverage are audited before reporting a successful resume."""
        run = production.planRun(self.args)
        production.runParticipant(self.participantArgs(run))
        plan = production.readJson(self.output/"plan.json")
        with patch("pylidsPipeline.bundle.videoMetadata", return_value={"frame_count": 4, "frame_width": 192, "frame_height": 192}):
            with self.assertRaisesRegex(ValueError, "Frame coverage"):
                production.auditParticipant(plan, self.data, self.output, "300")
        (self.output/"300/eye1/pupil/dlc_annotation.npz").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "incomplete, changed or mismatched"):
            production.auditParticipant(plan, self.data, self.output, "300")

    def test_resume_refuses_changed_cutoff_image_code_and_participant_selection(self):
        """A resumed run cannot quietly mix numerical settings, inputs or source versions."""
        production.planRun(self.args)
        self.args.resume = True
        for key, value in (("pupil_keypoint_cutoff", .4), ("container_sha256", "b"*64),
                           ("participants", ["300"]), ("seed", 42)):
            previous = getattr(self.args, key)
            setattr(self.args, key, value)
            with self.assertRaises(ValueError):
                production.planRun(self.args)
            setattr(self.args, key, previous)
        with patch("pylidsPipeline.production.getExtractorProvenance", return_value={**self.provenance, "git_commit": "different"}):
            with self.assertRaisesRegex(ValueError, "Resume inputs, code"):
                production.planRun(self.args)

    def test_wrong_device_or_batch_fails_before_publication(self):
        """A requested CUDA policy cannot hide CPU fallback or a changed DLC batch size."""
        run = production.planRun(self.args)
        for device, batch in (("cpu", 8), ("cuda:0", 16)):
            self.runnerDevice, self.runnerBatch = device, batch
            with self.assertRaisesRegex(RuntimeError, "execution settings differ"):
                production.runParticipant(self.participantArgs(run))
            self.assertFalse((self.output/"300/eye0/eyelid/manifest.json").exists())

    def test_queue_assigns_every_participant_once_and_continues_after_failure(self):
        """Concurrent claims are exclusive; failed work is retried only in another attempt."""
        run = production.planRun(self.args)
        attempt = self.output/".runs"/run
        with ThreadPoolExecutor(max_workers=4) as pool:
            claimed = list(pool.map(lambda lane: production.claimParticipant(attempt, lane), range(4)))
        self.assertEqual(sorted(item for item in claimed if item), ["300", "301"])
        production.finishParticipant(attempt, "300", 0, 1)
        production.finishParticipant(attempt, "301", 1, 0)
        self.assertIsNone(production.claimParticipant(attempt, 0))
        with redirect_stdout(io.StringIO()):
            code = production.reportRun(SimpleNamespace(output_folder=self.output, run_id=run))
        self.assertEqual(code, 1)
        self.assertEqual(production.readJson(attempt/"summary.json")["status"], "failed")

    def test_gpu_aliases_cannot_share_one_physical_device(self):
        """Different GPU selector strings are insufficient unless physical UUIDs differ."""
        run = production.planRun(self.args)
        attempt = self.output/".runs"/run
        production.registerGpu(attempt, 0, {"gpu_uuid": "same"}, 2)
        with self.assertRaisesRegex(RuntimeError, "distinct physical"):
            production.registerGpu(attempt, 1, {"gpu_uuid": "same"}, 2)

    def test_limited_pilot_can_resume_the_same_full_cohort_plan(self):
        """An attempt limit changes scheduling, without restricting the immutable cohort."""
        self.args.max_participants = 1
        pilot = production.planRun(self.args)
        plan = production.readJson(self.output/"plan.json")
        self.assertEqual(len(production.readJson(self.output/".runs"/pilot/"state.json")["order"]), 1)
        self.assertEqual(len(plan["inputs"]), 2)
        self.args.max_participants, self.args.resume = None, True
        resumed = production.planRun(self.args)
        self.assertEqual(production.readJson(self.output/"plan.json"), plan)
        self.assertEqual(len(production.readJson(self.output/".runs"/resumed/"state.json")["order"]), 2)

    def test_lane_keeps_draining_queue_after_participant_process_failure(self):
        """An independent failed process cannot prevent the next participant from running."""
        run = production.planRun(self.args)
        args = self.participantArgs(run)
        args.lane_index = 0
        attempt = self.output/".runs"/run

        def probe(command, **kwargs):
            """Save the disposable probe's metadata without needing a CUDA device."""
            production.writeJson(self.runtime, attempt/"lane-0-runtime.json")

        processes = []
        for status in (1, 0):
            process = Mock(returncode=status)
            process.poll.return_value = status
            process.__enter__ = Mock(return_value=process)
            process.__exit__ = Mock(return_value=False)
            processes.append(process)
        with patch("pylidsPipeline.production.subprocess.run", side_effect=probe), \
                patch("pylidsPipeline.production.subprocess.Popen", side_effect=processes) as launch:
            self.assertEqual(production.runLane(args), 1)
        self.assertEqual(launch.call_count, 2)
        states = production.readJson(attempt/"state.json")["participants"]
        self.assertEqual(sorted(record["status"] for record in states.values()), ["complete", "failed"])
        self.assertTrue((attempt/"lane-0-finished.json").is_file())

    def test_plan_rejects_missing_pairs_duplicates_dirty_source_and_oversubscription(self):
        """Invalid inputs/resources fail before workers or models are launched."""
        with patch("pylidsPipeline.production.getExtractorProvenance", return_value={**self.provenance, "working_tree_dirty": True}):
            with self.assertRaisesRegex(RuntimeError, "clean checkout"):
                production.planRun(self.args)
        with patch.dict(os.environ, {"SLURM_CPUS_PER_TASK": "2"}):
            with self.assertRaisesRegex(ValueError, "CPU allocation"):
                production.planRun(self.args)
        self.args.workers, self.args.gpus = 2, ["0", "0"]
        with self.assertRaisesRegex(ValueError, "distinct GPU"):
            production.planRun(self.args)
        (self.data/"301/eye1.mp4").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "missing"):
            production.sourceInventory(self.data)

    def test_memory_sampler_includes_ffmpeg_child(self):
        """Sampled process-tree RSS includes child processes and handles disappearing PIDs."""
        proc = self.root/"proc"
        for pid, rss, children in ((10, 100, "11 12"), (11, 40, "")):
            (proc/str(pid)/"task"/str(pid)).mkdir(parents=True)
            (proc/str(pid)/"status").write_text(f"VmRSS: {rss} kB\n")
            (proc/str(pid)/"task"/str(pid)/"children").write_text(children)
        self.assertEqual(production.sampleProcessTree(10, proc), 140*1024)

    def test_shell_rejects_cpu_memory_and_multinode_allocations(self):
        """Resource mistakes stop the actual shell launcher before creating output folders."""
        script = Path(__file__).resolve().parents[1]/"run.sh"
        base = {**os.environ, "DATA_ROOT": str(self.data), "SLURM_JOB_ID": "test",
                "SLURM_CPUS_PER_TASK": "32", "SLURM_JOB_NUM_NODES": "1",
                "SLURM_MEM_PER_NODE": "131072", "WORKERS": "4", "THREADS": "8", "WORKER_MEM_GB": "32"}
        for change, expected in (({"THREADS": "9"}, "CPU allocation"),
                                 ({"SLURM_MEM_PER_NODE": "64000"}, "memory allocation"),
                                 ({"SLURM_JOB_NUM_NODES": "2"}, "one node")):
            result = subprocess.run(["bash", str(script)], env={**base, **change}, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn(expected, result.stderr)


if __name__ == "__main__":
    unittest.main()
