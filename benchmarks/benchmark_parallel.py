"""Plan and audit a four-participant, one-versus-four-GPU Pylids benchmark.

The shell launcher owns Slurm steps and isolated container mounts. This module
runs inside the image for preflight and reporting, reusing the single-trial
extractor and array comparison without importing Pylids during reporting.
"""

import argparse
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import platform
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark_pylids import auditTrial, compareTrials
from pylidsPipeline.bundle import utcNow, videoMetadata, writeJsonAtomic
from pylidsPipeline.discovery import discoverEyeVideos
from pylidsPipeline.provenance import getExtractorProvenance


def buildPlan(args):
    """Validate four eye pairs and real CUDA devices; save the immutable trial plan."""
    import torch

    if len(set(args.participants)) != 4 or len(set(args.gpus)) != 4:
        raise ValueError("Select four distinct participants and GPU identifiers")
    budget = int(os.environ.get("SLURM_CPUS_PER_TASK", "0"))
    if budget < args.threads * 4:
        raise ValueError("The allocation must provide four workers' CPU thread budgets")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 4:
        raise RuntimeError("Exactly four visible CUDA GPUs are required")
    devices = []
    for index in range(4):
        result = torch.ones(1, device=f"cuda:{index}") + 1
        torch.cuda.synchronize(index)
        if result.item() != 2:
            raise RuntimeError(f"CUDA kernel check failed on device {index}")
        properties = torch.cuda.get_device_properties(index)
        devices.append({"uuid": str(properties.uuid), "properties": str(properties)})
        del result
    if len({device["uuid"] for device in devices}) != 4:
        raise RuntimeError("Four distinct physical GPU UUIDs are required")
    sources = {}
    for participant in args.participants:
        if Path(participant).name != participant or participant in (".", ".."):
            raise ValueError("Participant IDs must be single folder names")
        sources[participant] = {}
        for eye in discoverEyeVideos([args.data_folder / participant]):
            metadata = videoMetadata(eye.videoPath)
            if (metadata["frame_count"] is None or
                    metadata["frame_count"] < args.start_frame + args.frames):
                raise ValueError(f"Requested segment exceeds {eye.videoPath}")
            stat = eye.videoPath.stat()
            sources[participant][eye.eyeId] = {
                **metadata, "size_bytes": stat.st_size,
                "modified_time_ns": stat.st_mtime_ns,
            }
    provenance = getExtractorProvenance()
    if provenance["source_fingerprint"] is None:
        raise RuntimeError("Cannot determine the extractor source fingerprint")
    imageHash = os.environ.get("GLARE_CONTAINER_SHA256")
    if not imageHash:
        raise RuntimeError("The launcher must supply the SIF SHA-256")
    plan = {
        "started_at": utcNow(), "hostname": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "container_sha256": imageHash, "extractor_release": provenance,
        "participants": args.participants, "sources": sources,
        "gpu_ids": args.gpus, "devices": devices,
        "batch_size": args.batch_size, "threads": args.threads,
        "frames": args.frames, "start_frame": args.start_frame, "seed": args.seed,
        "phase_order": (["parallel", "sequential"] if args.phase_order == "parallel-first"
                        else ["sequential", "parallel"]),
    }
    writeJsonAtomic(plan, args.output_folder / "plan.json")
    # The shell captures this single line and passes it to every fresh worker.
    print(provenance["source_fingerprint"], flush=True)


def validateWorker(summary, plan, participant, deviceIndex):
    """Reject mismatched settings, changed sources, and accidental shared GPUs."""
    for key in ("container_sha256", "extractor_release", "batch_size", "threads",
                "frames", "start_frame", "seed", "hostname"):
        if summary[key] != plan[key]:
            raise ValueError(f"Worker {participant} has different {key}")
    if summary["device"] != "cuda" or summary.get("cuda_kernel_result") != 2:
        raise ValueError(f"Worker {participant} did not verify CUDA execution")
    if summary.get("gpu_uuid") != plan["devices"][deviceIndex]["uuid"]:
        raise ValueError(f"Worker {participant} ran on the wrong physical GPU")
    if (len(summary["runners"]) != 4 or
            any(runner["model_device"] != "cuda:0" or
                runner["device"] != "cuda:0" or
                runner["batch_size"] != plan["batch_size"]
                for runner in summary["runners"])):
        raise ValueError(f"Worker {participant} has unexpected runner settings")


def collectResults(folder):
    """Audit every trial and paired array comparison; return phase throughput and changes."""
    folder = Path(folder)
    plan = json.loads((folder / "plan.json").read_text())
    phases = {}
    for phase in ("sequential", "parallel"):
        timing = json.loads((folder / phase / "timing.json").read_text())
        wall = timing["end_epoch_seconds"] - timing["start_epoch_seconds"]
        if wall <= 0:
            raise ValueError(f"Invalid phase wall time: {phase}")
        workers = {}
        for index, participant in enumerate(plan["participants"]):
            summary, bundles = auditTrial(folder / phase / participant)
            validateWorker(summary, plan, participant, 0 if phase == "sequential" else index)
            expectedBundles = {
                f"{participant}/{eye}/{feature}"
                for eye in ("eye0", "eye1") for feature in ("eyelid", "pupil")
            }
            if set(bundles) != expectedBundles:
                raise ValueError(f"Unexpected participant bundles: {participant}")
            for relative, (manifest, _) in bundles.items():
                eye = relative.split("/")[1]
                source = plan["sources"][participant][eye]
                identity = manifest["input_video_identity"]
                if (manifest["extractor_release"] != plan["extractor_release"] or
                        manifest["extraction_config"]["batch_size"] != plan["batch_size"]):
                    raise ValueError(f"Manifest settings differ from the plan: {relative}")
                if (identity["size_bytes"] != source["size_bytes"] or
                        identity["modified_time_ns"] != source["modified_time_ns"] or
                        manifest["source_video"] != {
                            key: source[key] for key in
                            ("frame_count", "frame_width", "frame_height")
                        }):
                    raise ValueError(f"Source identity changed: {relative}")
            workers[participant] = {
                key: summary[key] for key in (
                    "gpu_uuid", "extraction_seconds", "initialization_seconds",
                    "process_cpu_seconds", "process_peak_rss_bytes",
                    "gpu_peak_allocated_bytes", "gpu_peak_reserved_bytes",
                    "stage_seconds",
                )
            }
        phases[phase] = {
            "wall_seconds": wall, "workers": workers,
            "eye_frames_per_second_both_models": 8 * plan["frames"] / wall,
        }
    comparisons = {}
    for participant in plan["participants"]:
        output = folder / "comparisons" / f"{participant}.json"
        options = argparse.Namespace(
            reference=folder / "sequential" / participant,
            candidate=folder / "parallel" / participant, output=output,
        )
        with redirect_stdout(io.StringIO()):
            compareTrials(options)
        report = json.loads(output.read_text())
        comparisons[participant] = report["comparisons"]
    speedup = phases["sequential"]["wall_seconds"] / phases["parallel"]["wall_seconds"]
    return {
        "status": "complete", "completed_at": utcNow(), "plan": plan,
        "phases": phases, "throughput_speedup": speedup,
        "four_gpu_scaling_efficiency": speedup / 4,
        "all_numeric_values_equal": all(
            array["changed_values"] == 0
            for participant in comparisons.values() for bundle in participant.values()
            for array in bundle["arrays"].values()
        ),
        "nonfinite_pattern_changes": sum(
            array["nonfinite_pattern_changes"]
            for participant in comparisons.values() for bundle in participant.values()
            for array in bundle["arrays"].values()
        ),
        "valid_fit_frame_changes": sum(
            bundle["valid_fit_frame_changes"]
            for participant in comparisons.values() for bundle in participant.values()
        ),
        "comparisons": comparisons,
    }


def main(arguments=None):
    """Parse preflight/report options and write a plan or a verified scaling report."""
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    plan = modes.add_parser("plan")
    plan.add_argument("--data-folder", type=Path, required=True)
    plan.add_argument("--participants", nargs=4, required=True)
    plan.add_argument("--gpus", nargs=4, required=True)
    plan.add_argument("--batch-size", type=int, default=8)
    plan.add_argument("--threads", type=int, default=8)
    plan.add_argument("--frames", type=int, default=2000)
    plan.add_argument("--start-frame", type=int, default=0)
    plan.add_argument("--seed", type=int, default=20261022)
    plan.add_argument("--phase-order", choices=("sequential-first", "parallel-first"),
                      default="sequential-first")
    report = modes.add_parser("report")
    for mode in (plan, report):
        mode.add_argument("--output-folder", type=Path, required=True)
    args = parser.parse_args(arguments)
    if args.mode == "plan":
        if (min(args.batch_size, args.threads, args.frames) < 1 or args.start_frame < 0 or
                not 0 <= args.seed < 2**32):
            parser.error("Invalid batch/thread/frame bounds or seed")
        buildPlan(args)
    else:
        try:
            result = collectResults(args.output_folder)
        except Exception as error:
            writeJsonAtomic({"status": "failed", "error": str(error)},
                            args.output_folder / "summary.json")
            raise
        writeJsonAtomic(result, args.output_folder / "summary.json")
        print(f"One versus four GPUs: {result['throughput_speedup']:.3f}x speedup; "
              f"numeric equality: {result['all_numeric_values_equal']}; "
              f"nonfinite changes: {result['nonfinite_pattern_changes']}; "
              f"fit validity changes: {result['valid_fit_frame_changes']}")


if __name__ == "__main__":
    main()
