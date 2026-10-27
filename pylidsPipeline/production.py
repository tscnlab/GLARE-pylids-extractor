"""Plan and supervise a resumable single-node queue of whole participants.

Only the participant/probe subprocesses load CUDA. A lane owns one GPU and a
private writable model cache, and starts a fresh Python process for every
participant. Export manifests, rather than queue status, decide cache reuse.
"""

from contextlib import contextmanager
import csv
import fcntl
import json
import os
from pathlib import Path
import platform
import re
import resource
import subprocess
import sys
import tempfile
import time
import traceback
import uuid

from pylidsPipeline.discovery import discoverEyeVideos
from pylidsPipeline.provenance import getExtractorProvenance, requireReleasedCheckout
from pylidsPipeline.pupil import validatePupilCutoff
from pylidsPipeline.runtime import configureThreads, executionPolicy, initializeCuda


def readJson(path):
    """Read a UTF-8 JSON file used by the queue or a completed worker."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def writeJson(value, path):
    """Lazily use the shared atomic writer without importing NumPy at startup."""
    from pylidsPipeline.bundle import writeJsonAtomic

    writeJsonAtomic(value, path)


@contextmanager
def queueLock(attempt):
    """Serialize short queue updates across the node's independent GPU lanes."""
    with (Path(attempt)/"queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def sourceInventory(dataFolder, participants=None):
    """Validate complete pairs and return relative paths, sizes and mtimes by ID."""
    root = Path(dataFolder).resolve()
    if participants:
        if len(set(participants)) != len(participants):
            raise ValueError("Participant selection contains duplicates")
        if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", item) for item in participants):
            raise ValueError("Participant IDs must be plain folder names")
        videos = discoverEyeVideos([root/item for item in participants])
    else:
        videos = discoverEyeVideos([root], recursive=True)
    inventory = {}
    for video in videos:
        relative = video.videoPath.relative_to(root)
        if relative.parts[0] != video.participantId or len(relative.parts) < 2:
            raise ValueError("Data root must contain one folder per participant")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", video.participantId):
            raise ValueError("Participant IDs must be plain folder names")
        stat = video.videoPath.stat()
        inventory.setdefault(video.participantId, {})[video.eyeId] = {
            "path": relative.as_posix(), "size_bytes": stat.st_size,
            "modified_time_ns": stat.st_mtime_ns,
        }
    return inventory


def checkSource(plan, dataFolder, participant):
    """Refuse input changes since planning; full-file hashes are recorded by extraction."""
    for source in plan["inputs"][participant].values():
        stat = (Path(dataFolder)/source["path"]).stat()
        if stat.st_size != source["size_bytes"] or stat.st_mtime_ns != source["modified_time_ns"]:
            raise RuntimeError(f"Input changed since planning: {source['path']}")


def checkSourceCode(plan):
    """Reject a checkout that changed since the immutable production plan."""
    if getExtractorProvenance() != plan["extractor_release"]:
        raise RuntimeError("Extractor checkout differs from the production plan")


def planRun(args):
    """Create an immutable cohort plan, or validate it exactly before a resume.

    Return a unique attempt ID. The shell launcher holds an output-root flock
    for the entire job; each attempt gets a fresh queue and immutable logs.
    """
    output, data = args.output_folder.resolve(), args.data_folder.resolve()
    if output == data or output in data.parents or data in output.parents:
        raise ValueError("Input and output roots must not overlap")
    if not 1 <= args.workers <= 4 or args.frames < 0 or args.batch_size < 1:
        raise ValueError("Use 1–4 workers, positive batch size and nonnegative frames")
    if len(args.gpus) != args.workers or len(set(args.gpus)) != args.workers:
        raise ValueError("Select one distinct GPU token per worker")
    if any(not re.fullmatch(r"(?:[0-9]+|GPU-[A-Za-z0-9-]+)", gpu) for gpu in args.gpus):
        raise ValueError("GPU selectors must be CUDA indices or GPU UUIDs")
    budget = int(os.environ.get("SLURM_CPUS_PER_TASK", "0"))
    if budget and args.workers * args.threads > budget:
        raise ValueError("Worker threads exceed the node CPU allocation")
    provenance = getExtractorProvenance()
    if provenance["working_tree_dirty"] is not False or provenance["git_commit"] is None:
        raise RuntimeError("Commit changes and run from a clean checkout")
    if args.require_release:
        requireReleasedCheckout(provenance)
    inventory = sourceInventory(data, args.participants)
    if args.expected_participants is not None and len(inventory) != args.expected_participants:
        raise ValueError(f"Expected {args.expected_participants} participants, found {len(inventory)}")
    maximum = getattr(args, "max_participants", None)
    if maximum is not None and maximum < 1:
        raise ValueError("max-participants must be positive")
    plan = {
        "plan_version": "1.0.0", "extractor_release": provenance,
        "inputs": inventory, "workers": args.workers,
        "execution": executionPolicy(args.threads, args.seed, args.container_sha256),
        "batch_size": args.batch_size, "pupil_keypoint_cutoff": validatePupilCutoff(args.pupil_keypoint_cutoff),
        "frames": args.frames or None, "features": ["eyelid", "pupil"],
        "require_release": args.require_release,
    }
    output.mkdir(parents=True, exist_ok=True)
    planPath = output/"plan.json"
    if args.resume:
        if readJson(planPath) != plan:
            raise ValueError("Resume inputs, code, image or settings differ; use a new output root")
    else:
        if planPath.exists() or any((output/item).exists() for item in inventory):
            raise FileExistsError("Output already contains a plan or participant exports; use --resume")
        writeJson(plan, planPath)
    attemptId = f"run-{os.environ.get('SLURM_JOB_ID', 'local')}-{uuid.uuid4().hex[:12]}"
    attempt = output/".runs"/attemptId
    attempt.mkdir(parents=True)
    # Larger inputs start first to reduce the tail; file size is only a scheduling heuristic.
    order = sorted(inventory, key=lambda item: (-sum(v["size_bytes"] for v in inventory[item].values()), item))
    if maximum is not None:
        order = order[:maximum]
    writeJson({"order": order, "participants": {item: {"status": "pending"} for item in order}}, attempt/"state.json")
    writeJson({"started_epoch_seconds": time.time(), "hostname": platform.node(),
               "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "gpu_selectors": args.gpus,
               "resume": args.resume, "scheduled_participants": order,
               "cohort_participant_count": len(inventory)}, attempt/"attempt.json")
    return attemptId


def claimParticipant(attempt, lane):
    """Atomically claim the next pending participant; failed work waits for a later resume."""
    with queueLock(attempt):
        state = readJson(Path(attempt)/"state.json")
        for participant in state["order"]:
            if state["participants"][participant]["status"] == "pending":
                state["participants"][participant] = {"status": "running", "lane": lane}
                writeJson(state, Path(attempt)/"state.json")
                return participant
    return None


def finishParticipant(attempt, participant, lane, returncode):
    """Record a terminal process status without treating it as proof of export validity."""
    with queueLock(attempt):
        state = readJson(Path(attempt)/"state.json")
        state["participants"][participant] = {
            "status": "complete" if returncode == 0 else "failed", "lane": lane, "exit_code": returncode,
        }
        writeJson(state, Path(attempt)/"state.json")


def registerGpu(attempt, lane, metadata, workers):
    """Register a physical GPU UUID and reject different aliases of the same device."""
    path = Path(attempt)/"gpus.json"
    with queueLock(attempt):
        records = readJson(path) if path.exists() else {}
        if str(lane) in records or any(record["gpu_uuid"] == metadata["gpu_uuid"] for record in records.values()):
            raise RuntimeError("GPU lanes must use distinct physical GPU UUIDs")
        records[str(lane)] = metadata
        if len(records) > workers:
            raise RuntimeError("Too many GPU lanes")
        writeJson(records, path)


def sampleProcessTree(pid, procRoot=Path("/proc")):
    """Return sampled Linux RSS for a process and its children, or None off Linux.

    This includes FFmpeg children, but sums RSS (shared pages can be counted
    twice) and can miss short peaks. It is not Slurm/cgroup MaxRSS accounting.
    """
    if not procRoot.is_dir():
        return None
    total, pending, seen = 0, [pid], set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        try:
            status = (procRoot/str(current)/"status").read_text()
            match = re.search(r"^VmRSS:\s+(\d+)\s+kB", status, re.MULTILINE)
            total += int(match[1])*1024 if match else 0
            children = procRoot/str(current)/"task"/str(current)/"children"
            pending.extend(int(item) for item in children.read_text().split())
        except (OSError, ValueError):
            continue  # Processes can exit between the status and children reads.
    return total


def runLane(args):
    """Preflight one private-cache GPU lane, then drain the shared participant queue."""
    output = args.output_folder.resolve()
    attempt = output/".runs"/args.run_id
    plan = readJson(output/"plan.json")
    if not 0 <= args.lane_index < plan["workers"]:
        raise ValueError("Lane index is outside the plan")
    entry = Path(__file__).resolve().parents[1]/"extract_parallel.py"
    common = [sys.executable, str(entry), "--output-folder", str(output), "--run-id", args.run_id]
    try:
        checkSourceCode(plan)
        probe = attempt/f"lane-{args.lane_index}-runtime.json"
        subprocess.run(common + ["probe", "--lane-index", str(args.lane_index)], check=True)
        registerGpu(attempt, args.lane_index, readJson(probe), plan["workers"])
        deadline = time.monotonic() + 180
        while len(readJson(attempt/"gpus.json")) != plan["workers"]:
            if list(attempt.glob("lane-*-failed.json")) or time.monotonic() > deadline:
                raise RuntimeError("A GPU lane failed or timed out during preflight")
            time.sleep(0.2)
    except Exception:
        writeJson({"error": traceback.format_exc()}, attempt/f"lane-{args.lane_index}-failed.json")
        raise
    failures = 0
    with (attempt/f"lane-{args.lane_index}-memory.csv").open("w", newline="") as memoryFile:
        writer = csv.writer(memoryFile)
        writer.writerow(["epoch_seconds", "participant", "process_tree_rss_bytes"])
        while (participant := claimParticipant(attempt, args.lane_index)) is not None:
            # A new interpreter per participant releases full-video allocations and
            # prevents framework caches accumulating across the entire cohort.
            with (attempt/f"{participant}.log").open("w") as log:
                command = common + ["participant", "--data-folder", str(args.data_folder),
                                    "--participant", participant, "--work-folder", str(args.work_folder),
                                    "--lane-index", str(args.lane_index)]
                with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT) as process:
                    while process.poll() is None:
                        writer.writerow([time.time(), participant, sampleProcessTree(process.pid)])
                        memoryFile.flush()
                        try:
                            process.wait(timeout=1)
                        except subprocess.TimeoutExpired:
                            pass
                returncode = process.returncode
            finishParticipant(attempt, participant, args.lane_index, returncode)
            failures += returncode != 0
    writeJson({"status": "failed" if failures else "complete", "failed_participants": failures},
              attempt/f"lane-{args.lane_index}-finished.json")
    return 1 if failures else 0


def probeGpu(args):
    """Exercise a lane's visible GPU in a disposable process before queue admission."""
    plan = readJson(args.output_folder/"plan.json")
    metadata = initializeCuda(plan["execution"])
    writeJson(metadata, args.output_folder/".runs"/args.run_id/f"lane-{args.lane_index}-runtime.json")


def auditParticipant(plan, dataFolder, output, participant, rehashSource=True):
    """Verify four trusted bundles, source identity, configuration and complete frame coverage.

    Return compact per-bundle QC records. Rehash inputs on resume; after fresh
    extraction use the hashes just produced by the extractor plus stat guards.
    Saved integrity checks do not establish scientific measurement accuracy.
    """
    from pylidsPipeline import __version__
    from pylidsPipeline.bundle import matchingExport, sha256File, videoMetadata
    from pylidsPipeline.extraction import _extractionConfig

    records = []
    for eye, source in sorted(plan["inputs"][participant].items()):
        video = Path(dataFolder)/source["path"]
        metadata = videoMetadata(video)
        expectedFrames = plan["frames"] or metadata["frame_count"]
        if (expectedFrames is None or expectedFrames < 1 or metadata["frame_count"] is None
                or metadata["frame_count"] < expectedFrames):
            raise ValueError(f"Unknown/insufficient source frame coverage: {video}")
        sourceHash = sha256File(video) if rehashSource and plan["frames"] is None else None
        hashes = set()
        for feature in plan["features"]:
            bundle = Path(output)/participant/eye/feature
            manifest = readJson(bundle/"manifest.json")
            identity = {"size_bytes": source["size_bytes"], "modified_time_ns": source["modified_time_ns"],
                        "sha256": sourceHash if rehashSource else manifest["input_video_sha256"],
                        "sha256_scope": "full_file" if plan["frames"] is None else "not_computed_for_short_test"}
            if plan["frames"] is not None:
                identity["sha256"] = None  # Bounded smoke tests intentionally have no full-input hash.
            config = _extractionConfig(feature, eye, plan["batch_size"], eye == "eye0", 0,
                                       plan["frames"], plan["extractor_release"],
                                       plan["pupil_keypoint_cutoff"], plan["execution"])
            if matchingExport(bundle, identity, config, __version__) is None:
                raise ValueError(f"Bundle is incomplete, changed or mismatched: {bundle}")
            qc = readJson(bundle/"qc.json")
            runtime = manifest.get("execution_runtime", {})
            runners = runtime.get("runners", [])
            if (qc["frame_count"] != expectedFrames
                    or manifest["analysis_video"]["frame_count"] != expectedFrames
                    or manifest["source_video"] != metadata
                    or len(runners) != 1 or runners[0]["device"] != "cuda:0"
                    or runners[0]["model_device"] != "cuda:0"
                    or runners[0]["batch_size"] != plan["batch_size"]
                    or runtime.get("policy") != plan["execution"]):
                raise ValueError(f"Frame coverage or execution evidence differs: {bundle}")
            hashes.add(manifest["input_video_sha256"])
            if plan["frames"] is None and not manifest["input_video_sha256"]:
                raise ValueError("Full extraction requires complete source SHA-256")
            records.append({"bundle": f"{participant}/{eye}/{feature}",
                            "frame_count": expectedFrames, "valid_fit_fraction": qc["valid_fit_fraction"],
                            "quality_status": qc["quality_status"], "warnings": qc["warnings"]})
        if len(hashes) != 1:
            raise ValueError("Both features must identify the same source video")
    return records


def runParticipant(args):
    """Extract/audit one participant and save success/failure evidence for this attempt."""
    output = args.output_folder.resolve()
    plan = readJson(output/"plan.json")
    configureThreads(plan["execution"]["threads"])
    from pylidsPipeline.bundle import utcNow

    reportPath = output/".runs"/args.run_id/f"{args.participant}.json"
    report = {"participant": args.participant, "lane": args.lane_index, "status": "running",
              "started_at": utcNow(), "started_epoch_seconds": time.time(), "reused": False}
    writeJson(report, reportPath)
    try:
        checkSourceCode(plan)
        checkSource(plan, args.data_folder, args.participant)
        manifests = [output/args.participant/eye/feature/"manifest.json"
                     for eye in ("eye0", "eye1") for feature in plan["features"]]
        if all(path.is_file() for path in manifests):
            # Verify bytes and source hashes before skipping. Queue status alone
            # must never allow a corrupt or conflicting export to be reused.
            report["bundles"] = auditParticipant(plan, args.data_folder, output, args.participant)
            report["reused"] = True
        else:
            runtime = initializeCuda(plan["execution"])
            report["execution_runtime"] = runtime
            from pylidsPipeline.batch import extractDataFolders

            args.work_folder.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=f"{args.participant}-", dir=args.work_folder) as work:
                results = extractDataFolders(
                    [args.data_folder/args.participant], output, workFolder=Path(work),
                    batchSize=plan["batch_size"], testDurationFrames=plan["frames"],
                    pupilKeypointCutoff=plan["pupil_keypoint_cutoff"],
                    requireRelease=plan["require_release"], executionConfig=plan["execution"],
                    executionMetadata=runtime,
                )
            report["reused_bundles"] = [item["output"] for item in results if item["reused"]]
            report["bundles"] = auditParticipant(plan, args.data_folder, output, args.participant, rehashSource=False)
            import torch

            report["gpu_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(0)
            report["gpu_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(0)
        checkSource(plan, args.data_folder, args.participant)
        checkSourceCode(plan)
        report.update(status="complete", completed_at=utcNow())
    except Exception:
        report.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        report["elapsed_seconds"] = time.time()-report["started_epoch_seconds"]
        report["process_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
            1 if sys.platform == "darwin" else 1024)
        writeJson(report, reportPath)


def reportRun(args):
    """Summarize all terminal lane results; incomplete or failed work yields a failed run."""
    output = args.output_folder
    plan = readJson(output/"plan.json")
    attempt = output/".runs"/args.run_id
    state = readJson(attempt/"state.json")
    failed = [item for item, record in state["participants"].items() if record["status"] != "complete"]
    reports = {}
    for participant in state["order"]:
        path = attempt/f"{participant}.json"
        if path.is_file():
            reports[participant] = readJson(path)
        if reports.get(participant, {}).get("status") != "complete" and participant not in failed:
            failed.append(participant)
    checkSourceCode(plan)
    gpuRecords = readJson(attempt/"gpus.json") if (attempt/"gpus.json").exists() else {}
    lanesComplete = (len(gpuRecords) == plan["workers"]
                     and len(list(attempt.glob("lane-*-finished.json"))) == plan["workers"])
    result = {"status": "failed" if failed or not lanesComplete or list(attempt.glob("lane-*-failed.json")) else "complete",
              "failed_or_incomplete_participants": failed, "participants": reports,
              "gpu_lanes": gpuRecords, "all_lanes_finished": lanesComplete,
              "attempt_participant_count": len(state["order"]),
              "cohort_participant_count": len(plan["inputs"]),
              "scope": "whole_cohort" if len(state["order"]) == len(plan["inputs"]) else "participant_subset",
              "elapsed_seconds": time.time()-readJson(attempt/"attempt.json")["started_epoch_seconds"],
              "extractor_release": plan["extractor_release"], "execution_policy": plan["execution"],
              "memory_note": "Python peaks exclude children; lane CSVs sample process-tree RSS, not cgroup MaxRSS."}
    writeJson(result, attempt/"summary.json")
    print(json.dumps({key: value for key, value in result.items() if key != "participants"}, indent=2))
    return 0 if result["status"] == "complete" else 1
