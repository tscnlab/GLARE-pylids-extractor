"""Time one bounded/full-length Pylids trial, or compare its exported arrays.

Instrumentation is scoped to this script and the pinned Pylids/DLC APIs. The
normal extractor's defaults and numerical fitting functions are unchanged.
"""

import argparse
from contextlib import ExitStack
from functools import wraps
import importlib
import json
import os
from pathlib import Path
import platform
import random
import resource
import sys
import time
import traceback
from unittest.mock import patch


PROCESS_START = time.perf_counter()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
THREAD_VARIABLES = (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
)


def configureThreads(threads):
    """Set native thread limits before numerical imports; reject CPU oversubscription."""
    budget = int(os.environ.get("SLURM_CPUS_PER_TASK", "0"))
    if budget and threads > budget:
        raise ValueError("--threads exceeds SLURM_CPUS_PER_TASK")
    for variable in THREAD_VARIABLES:
        os.environ[variable] = str(threads)


def timed(function, stage, events, current, synchronize):
    """Wrap a callable with synchronized wall timing and its active bundle label."""
    @wraps(function)
    def measured(*args, **kwargs):
        """Call the original function and append timing even when it fails."""
        synchronize()
        started = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            synchronize()
            events.append({
                "stage": stage, "bundle": current[0],
                "seconds": time.perf_counter() - started,
            })

    return measured


def auditTrial(folder):
    """Read a completed trial and verify hashes, bounds, and every bundle's QC."""
    from pylidsPipeline.bundle import sha256File, validateNpzArchive

    folder = Path(folder)
    summary = json.loads((folder / "summary.json").read_text())
    if summary["status"] != "complete":
        raise ValueError(f"Incomplete trial: {folder}")
    bundles = {}
    for relative in summary["bundles"]:
        bundle = folder / "exports" / relative
        manifest = json.loads((bundle / "manifest.json").read_text())
        for filename, hashKey in (("dlc_annotation.npz", "npz_sha256"),
                                  ("qc.json", "qc_sha256")):
            if sha256File(bundle / filename) != manifest[hashKey]:
                raise ValueError(f"Invalid {filename} hash: {bundle}")
        validateNpzArchive(bundle / "dlc_annotation.npz")
        qc = json.loads((bundle / "qc.json").read_text())
        config = manifest["extraction_config"]
        expectedFrames = (summary["frames"] if summary["frames"] is not None else
                          summary["source_videos"][relative.split("/")[-2]]["frame_count"])
        if (manifest["reused"] or qc["integrity_status"] != "pass" or
                expectedFrames is None or expectedFrames < 1 or
                qc["frame_count"] != expectedFrames or
                manifest["analysis_video"]["frame_count"] != expectedFrames or
                config["test_start_frame"] != summary["start_frame"] or
                config["test_duration_frames"] != summary["frames"]):
            raise ValueError(f"Unexpected frame coverage or reused bundle: {bundle}")
        if summary["frames"] is None and (
                manifest["input_video_identity"]["sha256_scope"] != "full_file" or
                not manifest["input_video_sha256"]):
            raise ValueError(f"Full-length pilot requires complete source hashes: {bundle}")
        bundles[relative] = (manifest, qc)
    if len(bundles) != 4:
        raise ValueError("Expected both eyes and both models (four bundles)")
    return summary, bundles


def stageTotals(events, extractionSeconds):
    """Convert nested successful-stage timings into a disjoint extraction breakdown."""
    totals = {}
    for event in events:
        totals[event["stage"]] = totals.get(event["stage"], 0) + event["seconds"]
    return {
        "clip_preparation": totals["preparation"],
        "model_loading": totals["model_load"],
        "video_decode_preprocessing_and_inference": totals["video_inference"],
        "keypoint_io_and_setup": (
            totals["keypoints"] - totals["model_load"] - totals["video_inference"]
        ),
        "geometry_assembly_and_npz": totals["pylids_analysis"] - totals["keypoints"],
        "bundle_validation_and_publication": totals["bundle"] - totals["pylids_analysis"],
        "other_extraction": extractionSeconds - totals["bundle"] - totals["preparation"],
    }


def runTrial(args):
    """Run both models/eyes, with frames=0 selecting full videos and source hashing."""
    configureThreads(args.threads)
    folder = args.output_folder.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    from pylidsPipeline.bundle import (
        ffmpegVersion, runtimeMetadata, utcNow, videoMetadata, writeJsonAtomic,
    )
    from pylidsPipeline.discovery import discoverEyeVideos
    from pylidsPipeline.provenance import getExtractorProvenance

    work = (args.work_folder or folder / "work").resolve()
    work.mkdir(parents=True, exist_ok=False)
    events, runners, current = [], [], [None]
    summary = {
        "status": "running", "started_at": utcNow(),
        "hostname": platform.node(), "runtime": runtimeMetadata(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "container_sha256": os.environ.get("GLARE_CONTAINER_SHA256"),
        "extractor_release": getExtractorProvenance(),
        "device": args.device, "batch_size": args.batch_size,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "threads": args.threads, "torch_interop_threads": 1,
        "opencv_threads": 1, "seed": args.seed,
        "start_frame": args.start_frame, "frames": args.frames or None,
        "thread_environment": {key: os.environ[key] for key in THREAD_VARIABLES},
        "cpu_affinity": (sorted(os.sched_getaffinity(0))
                         if hasattr(os, "sched_getaffinity") else None),
        "events": events, "runners": runners, "bundles": [],
    }
    writeJsonAtomic(summary, folder / "summary.json")
    try:
        if (args.expected_source is not None and
                summary["extractor_release"]["source_fingerprint"] != args.expected_source):
            raise RuntimeError("Extractor source differs from the controller plan")
        import cv2
        import numpy as np
        import torch
        import pylidsPipeline.batch as batch

        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
        cv2.setNumThreads(1)
        summary.update({
            "torch_version": torch.__version__, "cuda_build": torch.version.cuda,
            "torch_threads": torch.get_num_threads(),
            "ffmpeg_version": ffmpegVersion(),
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
        })
        cuda = args.device == "cuda"
        if cuda:
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but unavailable; CPU fallback refused")
            # Exercise an actual kernel before loading DLC or starting a timed trial.
            value = torch.ones(1, device="cuda:0") + 1
            torch.cuda.synchronize()
            summary["cuda_kernel_result"] = value.item()
            summary["gpu"] = str(torch.cuda.get_device_properties(0))
            summary["gpu_uuid"] = str(torch.cuda.get_device_properties(0).uuid)
            del value
            torch.cuda.reset_peak_memory_stats(0)

        def synchronize():
            """Finish this process's GPU work before reading a wall clock."""
            if cuda:
                torch.cuda.synchronize(0)

        videos = discoverEyeVideos([args.data_folder])
        summary["source_videos"] = {}
        for video in videos:
            metadata = videoMetadata(video.videoPath)
            count = metadata["frame_count"]
            if count is None or count < 1 or count < args.start_frame + args.frames:
                raise ValueError(f"Requested segment exceeds video: {video.videoPath}")
            summary["source_videos"][video.eyeId] = metadata

        started = time.perf_counter()
        pylids = importlib.import_module("pylids")
        implementation = importlib.import_module("pylids.pylids")
        dlcVideos = importlib.import_module(
            "deeplabcut.pose_estimation_pytorch.apis.videos"
        )
        summary["pylids_import_seconds"] = time.perf_counter() - started
        originalAnalyze = implementation.deeplabcut.analyze_videos
        originalRunner = dlcVideos.utils.get_pose_inference_runner
        originalExtract = batch.extractOutput
        measuredPrepare = timed(batch.prepareAnalysisVideo, "preparation", events,
                                current, synchronize)

        def prepareClip(**options):
            """Label each eye's preparation independently of its two feature bundles."""
            current[0] = f"{options['participantId']}/{options['eyeId']}"
            try:
                return measuredPrepare(**options)
            finally:
                current[0] = None

        def explicitDevice(*positional, **options):
            """Pass an explicit device through Pylids to the supported DLC API."""
            options["device"] = "cuda:0" if cuda else "cpu"
            return originalAnalyze(*positional, **options)

        def checkedRunner(*positional, **options):
            """Load a runner and verify the model really uses the requested device/batch."""
            runner = originalRunner(*positional, **options)
            modelDevice = str(next(runner.model.parameters()).device)
            record = {
                "bundle": current[0], "device": str(runner.device),
                "model_device": modelDevice, "batch_size": runner.batch_size,
                "snapshot": str(runner.snapshot_path),
            }
            runners.append(record)
            expected = "cuda:0" if cuda else "cpu"
            if (modelDevice != expected or str(runner.device) != expected or
                    runner.batch_size != args.batch_size):
                raise RuntimeError(f"DLC settings differ from the trial: {record}")
            return runner

        measuredExtract = timed(originalExtract, "bundle", events, current, synchronize)

        def extractBundle(**options):
            """Label one feature bundle for all nested stage measurements."""
            current[0] = "/".join(Path(options["outputFolder"]).parts[-3:])
            try:
                return measuredExtract(**options)
            finally:
                current[0] = None

        targets = (
            (pylids, "analyze_video", "pylids_analysis"),
            (implementation, "dlc_estimate_kpts", "keypoints"),
            (dlcVideos, "video_inference", "video_inference"),
        )
        summary["initialization_seconds"] = time.perf_counter() - PROCESS_START
        before = resource.getrusage(resource.RUSAGE_SELF)
        with ExitStack() as stack:
            stack.enter_context(patch.object(
                implementation.deeplabcut, "analyze_videos", explicitDevice,
            ))
            stack.enter_context(patch.object(
                dlcVideos.utils, "get_pose_inference_runner",
                timed(checkedRunner, "model_load", events, current, synchronize),
            ))
            stack.enter_context(patch.object(batch, "extractOutput", extractBundle))
            stack.enter_context(patch.object(batch, "prepareAnalysisVideo", prepareClip))
            for owner, name, stage in targets:
                stack.enter_context(patch.object(
                    owner, name, timed(getattr(owner, name), stage, events,
                                      current, synchronize),
                ))
            started = time.perf_counter()
            results = batch.extractDataFolders(
                [args.data_folder], folder / "exports", workFolder=work,
                batchSize=args.batch_size, testStartFrame=args.start_frame,
                testDurationFrames=args.frames or None, progress=True,
            )
            synchronize()
            summary["extraction_seconds"] = time.perf_counter() - started
        if (args.expected_source is not None and
                getExtractorProvenance()["source_fingerprint"] != args.expected_source):
            raise RuntimeError("Extractor source changed during the trial")
        after = resource.getrusage(resource.RUSAGE_SELF)
        summary["process_cpu_seconds"] = (
            after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime
        )
        summary["stage_seconds"] = stageTotals(events, summary["extraction_seconds"])
        summary["process_peak_rss_bytes"] = (
            after.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        )
        summary["bundles"] = [
            str(Path(result["output"]).parent.relative_to(folder / "exports"))
            for result in results
        ]
        if any(result["reused"] for result in results) or len(runners) != 4:
            raise RuntimeError("Expected four fresh model passes")
        if cuda:
            summary["gpu_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(0)
            summary["gpu_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(0)
        summary.update({"status": "complete", "completed_at": utcNow()})
        writeJsonAtomic(summary, folder / "summary.json")
        _, bundles = auditTrial(folder)
        summary["quality"] = {key: qc for key, (_, qc) in bundles.items()}
        summary["process_seconds_before_final_report"] = time.perf_counter() - PROCESS_START
        # Each eye frame is counted once even though two models analyze it.
        summary["eye_frames"] = (
            2 * args.frames if args.frames else
            sum(video["frame_count"] for video in summary["source_videos"].values())
        )
        summary["eye_frames_per_second_both_models"] = (
            summary["eye_frames"] / summary["extraction_seconds"]
        )
        writeJsonAtomic(summary, folder / "summary.json")
        print(json.dumps(summary, indent=2), flush=True)
    except Exception:
        summary.update({"status": "failed", "error": traceback.format_exc()})
        writeJsonAtomic(summary, folder / "summary.json")
        raise


def numericArrays(archive):
    """Return numeric fields from an NPZ or mapping, expanding pupil ellipse dictionaries."""
    import numpy as np

    arrays = {}
    names = archive.files if hasattr(archive, "files") else archive
    for name in names:
        value = archive[name]
        if name == "ellipse":
            for field in ("center", "axes", "angle"):
                arrays[f"ellipse.{field}"] = np.asarray([row[field] for row in value])
        elif value.dtype.kind in "biuf":
            arrays[name.replace("ellipse_", "ellipse.")] = value
        else:
            raise ValueError(f"Unsupported array for comparison: {name}")
    return arrays


def fitValidity(data, feature, frameCount):
    """Return the exact per-frame fit-validity mask used by the extractor's QC."""
    from pylidsPipeline.bundle import _allFiniteByFrame, _ellipseValid, _positiveByFrame

    if feature == "eyelid":
        return (_allFiniteByFrame(data["eyelid_x"], frameCount) &
                _allFiniteByFrame(data["eyelid_up_y"], frameCount) &
                _allFiniteByFrame(data["eyelid_lo_y"], frameCount))
    return (_ellipseValid(data, frameCount) &
            _positiveByFrame(data["diameter"], frameCount) &
            _allFiniteByFrame(data["norm_pos"], frameCount))


def compareTrials(args):
    """Verify matching inputs and report numeric and missing-value changes, without tolerances."""
    import numpy as np
    from pylidsPipeline.bundle import buildQc, writeJsonAtomic

    left, leftBundles = auditTrial(args.reference)
    right, rightBundles = auditTrial(args.candidate)
    for key in ("frames", "start_frame", "seed", "container_sha256", "extractor_release",
                "cudnn_benchmark", "cudnn_deterministic", "cudnn_allow_tf32",
                "matmul_allow_tf32", "float32_matmul_precision"):
        if left[key] != right[key]:
            raise ValueError(f"Trials have different {key}")
    if leftBundles.keys() != rightBundles.keys():
        raise ValueError("Trials have different participant/eye/model bundles")
    comparisons = {}
    for relative, (manifest, qc) in leftBundles.items():
        otherManifest, otherQc = rightBundles[relative]
        configs = [{key: value for key, value in item["extraction_config"].items()
                    if key != "batch_size"} for item in (manifest, otherManifest)]
        if configs[0] != configs[1]:
            raise ValueError(f"Different extraction settings: {relative}")
        for key in ("input_video_identity", "analysis_video", "model_id", "pylids_source",
                    "deeplabcut_version", "torch_version", "numpy_version", "opencv_version"):
            if manifest[key] != otherManifest[key]:
                raise ValueError(f"Different {key}: {relative}")
        # Compare only artifacts generated by these trials; pupil ellipses are
        # object dictionaries in the pinned Pylids NPZ format.
        with (np.load(args.reference / "exports" / relative / "dlc_annotation.npz",
                      allow_pickle=True) as first,
              np.load(args.candidate / "exports" / relative / "dlc_annotation.npz",
                      allow_pickle=True) as second):
            raw = {key: first[key] for key in first.files}
            otherRaw = {key: second[key] for key in second.files}
        feature = relative.split("/")[-1]
        if buildQc(raw, feature) != qc or buildQc(otherRaw, feature) != otherQc:
            raise ValueError(f"QC does not match exported arrays: {relative}")
        valid = fitValidity(raw, feature, qc["frame_count"])
        otherValid = fitValidity(otherRaw, feature, otherQc["frame_count"])
        arrays = numericArrays(raw)
        otherArrays = numericArrays(otherRaw)
        if arrays.keys() != otherArrays.keys():
            raise ValueError(f"Different NPZ fields: {relative}")
        changes = {}
        for name, value in arrays.items():
            other = otherArrays[name]
            if value.shape != other.shape or value.dtype != other.dtype:
                raise ValueError(f"Different shape/dtype: {relative}/{name}")
            finite = np.isfinite(value) & np.isfinite(other)
            difference = np.abs(value[finite].astype(float) - other[finite].astype(float))
            same = (value == other) | (np.isnan(value) & np.isnan(other))
            changes[name] = {
                "values": int(value.size), "changed_values": int((~same).sum()),
                "nonfinite_pattern_changes": int((
                    (np.isnan(value) != np.isnan(other)) |
                    (np.isposinf(value) != np.isposinf(other)) |
                    (np.isneginf(value) != np.isneginf(other))
                ).sum()),
                "mean_absolute_difference": float(difference.mean()) if difference.size else None,
                "max_absolute_difference": float(difference.max()) if difference.size else None,
            }
        comparisons[relative] = {
            "arrays": changes,
            "valid_fit_frame_changes": int((valid != otherValid).sum()),
            "valid_fits": [qc["valid_fit_frame_count"], otherQc["valid_fit_frame_count"]],
            "quality_status": [qc["quality_status"], otherQc["quality_status"]],
        }
    report = {
        "reference": str(args.reference), "candidate": str(args.candidate),
        "settings": {
            label: {key: trial[key] for key in ("device", "batch_size", "threads", "seed")}
            for label, trial in (("reference", left), ("candidate", right))
        },
        "extraction_speedup": left["extraction_seconds"] / right["extraction_seconds"],
        "comparisons": comparisons,
    }
    writeJsonAtomic(report, args.output)
    print(json.dumps(report, indent=2))


def main(arguments=None):
    """Parse one short benchmark trial or a pairwise artifact comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    run = modes.add_parser("run")
    run.add_argument("--data-folder", type=Path, required=True, help="One participant folder")
    run.add_argument("--output-folder", type=Path, required=True, help="Must not exist")
    run.add_argument("--work-folder", type=Path, help="Fresh clip directory on local scratch")
    run.add_argument("--device", choices=("cpu", "cuda"), required=True)
    run.add_argument("--batch-size", type=int, default=8)
    run.add_argument("--threads", type=int, default=8)
    run.add_argument("--start-frame", type=int, default=0)
    run.add_argument("--frames", type=int, default=60,
                     help="Frames per eye; 0 analyzes each complete eye video")
    run.add_argument("--seed", type=int, default=20261022)
    run.add_argument("--expected-source", help="Refuse source changes after a controller plan")
    compare = modes.add_parser("compare")
    compare.add_argument("--reference", type=Path, required=True)
    compare.add_argument("--candidate", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(arguments)
    if args.mode == "run":
        if min(args.batch_size, args.threads) < 1 or min(args.frames, args.start_frame) < 0:
            parser.error("batch size/threads must be positive; frames/start must be nonnegative")
        if args.frames == 0 and args.start_frame != 0:
            parser.error("Full-length mode (--frames 0) requires --start-frame 0")
        if not 0 <= args.seed < 2**32:
            parser.error("seed must be between 0 and 2**32 - 1")
        runTrial(args)
    else:
        compareTrials(args)


if __name__ == "__main__":
    main()
