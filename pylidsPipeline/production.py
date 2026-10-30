"""Run whole participants in isolated GPU containers, without persistent queue state."""

import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

from pylidsPipeline.discovery import discoverEyeVideos
from pylidsPipeline.provenance import getExtractorProvenance, requireReleasedCheckout
from pylidsPipeline.runtime import configureThreads, executionPolicy, initializeCuda


def assignedParticipants(data, lane, workers, expected):
    """Validate the cohort and return this lane's disjoint, size-balanced assignments."""
    if not 0 <= lane < workers:
        raise ValueError("Lane index must be within the worker count")
    sizes = {}
    for video in discoverEyeVideos([data], recursive=True):
        sizes[video.participantId] = sizes.get(video.participantId, 0) + video.videoPath.stat().st_size
    if len(sizes) != expected:
        raise ValueError(f"Expected {expected} participants; found {len(sizes)}")
    # Greedy file-size balancing is only scheduling; each source remains intact.
    groups, totals = [[] for _ in range(workers)], [0] * workers
    for participant in sorted(sizes, key=lambda item: (-sizes[item], item)):
        index = min(range(workers), key=lambda worker: (totals[worker], worker))
        groups[index].append(participant)
        totals[index] += sizes[participant]
    return groups[lane]


def runLane(args):
    """Start a fresh interpreter per assigned participant and return a failing job status if any fails."""
    participants = assignedParticipants(args.data_folder, args.lane_index, args.workers, args.expected_participants)
    if any((args.output_folder / participant).exists() for participant in participants):
        raise FileExistsError("Participant outputs already exist; use a new output folder")
    provenance = getExtractorProvenance()
    if provenance["working_tree_dirty"] is not False:
        raise RuntimeError("Commit the intended code before production")
    if args.require_release:
        requireReleasedCheckout(provenance)
    args.log_folder.mkdir(parents=True, exist_ok=True)
    status = 0
    for participant in participants:
        command = [sys.executable, str(Path(__file__).resolve().parents[1] / "extract_parallel.py"),
                   "participant", "--data-folder", str(args.data_folder), "--output-folder", str(args.output_folder),
                   "--log-folder", str(args.log_folder), "--work-folder", str(args.work_folder),
                   "--participant", participant, "--threads", str(args.threads), "--batch-size", str(args.batch_size),
                   "--seed", str(args.seed), "--pupil-keypoint-cutoff", str(args.pupil_keypoint_cutoff),
                   "--expected-source", provenance["source_fingerprint"]]
        if args.require_release:
            command.append("--require-release")
        with (args.log_folder / f"{participant}.log").open("w") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        if result.returncode:
            status = 1
    return status


def runParticipant(args):
    """Apply the measured numerical policy, extract and record compact internal run evidence."""
    configureThreads(args.threads)
    from pylidsPipeline.batch import extractDataFolders
    from pylidsPipeline.bundle import writeJsonAtomic

    provenance = getExtractorProvenance()
    if provenance["source_fingerprint"] != args.expected_source:
        raise RuntimeError("The checkout changed during production")
    policy = executionPolicy(args.threads, args.seed, os.environ["GLARE_CONTAINER_SHA256"])
    runtime = initializeCuda(policy)
    started = time.perf_counter()
    report = {"command": [sys.executable, *sys.argv], "extractor_release": provenance,
              "execution": runtime, "status": "failed"}
    try:
        args.work_folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=args.participant + "-", dir=args.work_folder) as work:
            extractDataFolders([args.data_folder / args.participant], args.output_folder,
                               workFolder=Path(work), batchSize=args.batch_size,
                               pupilKeypointCutoff=args.pupil_keypoint_cutoff,
                               requireRelease=args.require_release, executionConfig=policy, executionMetadata=runtime)
        if getExtractorProvenance() != provenance:
            raise RuntimeError("The checkout changed during production")
        report["status"] = "complete"
    finally:
        report["elapsed_seconds"] = time.perf_counter() - started
        report["peak_process_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        writeJsonAtomic(report, args.log_folder / f"{args.participant}.json")
