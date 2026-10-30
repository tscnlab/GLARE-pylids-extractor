"""Coordinate discovery, preprocessing, and Pylids feature extraction."""

import sys
import random
import tempfile
from contextlib import ExitStack
from pathlib import Path

from pylidsPipeline.bundle import sha256File
from pylidsPipeline.discovery import discoverEyeVideos
from pylidsPipeline.extraction import extractOutput
from pylidsPipeline.preprocessing import prepareAnalysisVideo
from pylidsPipeline.provenance import (
    getExtractorProvenance,
    requireReleasedCheckout,
)
from pylidsPipeline.timing import readEyeTiming, writeEyeTiming
from pylidsPipeline.pupil import defaultPupilKeypointCutoff, validatePupilCutoff


featureOrder = ("eyelid", "pupil")


def _normalizeFeatures(features):
    """Validate feature names and return them in deterministic model order."""
    if isinstance(features, str):
        features = (features,)
    requested = set(features)
    if not requested or not requested.issubset(featureOrder):
        raise ValueError("features must contain eyelid, pupil, or both")
    return tuple(feature for feature in featureOrder if feature in requested)


def extractDataFolders(
    dataFolders,
    outputFolder,
    recursive=False,
    features=featureOrder,
    workFolder=None,
    batchSize=8,
    testStartFrame=0,
    testDurationFrames=None,
    progress=True,
    requireRelease=False,
    pupilKeypointCutoff=defaultPupilKeypointCutoff,
    executionConfig=None,
    executionMetadata=None,
    randomSeed=20261022,
):
    """Extract requested Pylids features from one or more participant folders.

    ``dataFolders`` identifies participants or recursive participant roots and
    ``outputFolder`` receives eye/feature bundles. Prepared video clips and
    source hashes are shared across requested features. The returned list has
    one result dictionary per participant, eye, and feature.
    Optional execution settings and observed runtime evidence are forwarded to
    every bundle by the production worker.
    """
    import numpy as np
    import torch

    if executionConfig is not None:
        randomSeed = executionConfig["seed"]
    if isinstance(randomSeed, bool) or not isinstance(randomSeed, int) or not 0 <= randomSeed < 2**32:
        raise ValueError("Seed must be an integer in [0, 2**32)")
    random.seed(randomSeed)
    np.random.seed(randomSeed)
    torch.manual_seed(randomSeed)
    features = _normalizeFeatures(features)
    pupilKeypointCutoff = validatePupilCutoff(pupilKeypointCutoff)
    if batchSize < 1:
        raise ValueError("batchSize must be at least one")
    if not isinstance(testStartFrame, int) or testStartFrame < 0:
        raise ValueError("testStartFrame must be a nonnegative integer")
    if (testDurationFrames is not None and
            (not isinstance(testDurationFrames, int) or testDurationFrames < 1)):
        raise ValueError("testDurationFrames must be a positive integer")
    isTest = testStartFrame != 0 or testDurationFrames is not None

    extractorProvenance = getExtractorProvenance()
    if requireRelease:
        requireReleasedCheckout(extractorProvenance)

    eyeVideos = discoverEyeVideos(dataFolders, recursive=recursive)
    outputFolder = Path(outputFolder).resolve()
    with ExitStack() as stack:
        if workFolder is None:
            workFolder = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="glare-pylids-")))
        else:
            workFolder = Path(workFolder).resolve()
        timing = {}
        for video in eyeVideos:
            samples, metadata = readEyeTiming(video.videoPath, video.eyeId, testStartFrame, testDurationFrames)
            timing[(video.participantId, video.eyeId)] = (samples, metadata)
            destination = outputFolder / video.participantId / video.eyeId
            if (destination / "frame_timestamps.csv").exists() or any((destination / feature / name).exists() for feature in features for name in ("manifest.json", "qc.json", "dlc_annotation.npz")):
                raise FileExistsError("Outputs already exist; use a new output folder")
        preparedVideos = {}
        sourceHashes = {}
        results = []

        for feature in features:
            for eyeVideo in eyeVideos:
                featureOutput = (
                    outputFolder
                    / eyeVideo.participantId
                    / eyeVideo.eyeId
                    / feature
                )
                key = (eyeVideo.participantId, eyeVideo.eyeId)
                sourceHash = None
                if not isTest:
                    if key not in sourceHashes:
                        sourceHashes[key] = sha256File(eyeVideo.videoPath)
                    sourceHash = sourceHashes[key]
                if key not in preparedVideos:
                    if progress:
                        action = "Rotating" if eyeVideo.rotate180 else "Preparing"
                        if testDurationFrames is None and testStartFrame:
                            suffix = f" (frame {testStartFrame} to end)"
                        elif testDurationFrames is not None:
                            suffix = (
                                f" ({testDurationFrames} frames from frame "
                                f"{testStartFrame})"
                            )
                        else:
                            suffix = ""
                        print(
                            f"{action} {eyeVideo.participantId}/{eyeVideo.eyeId}"
                            f"{suffix}: {eyeVideo.videoPath}",
                            file=sys.stderr,
                            flush=True,
                        )
                    preparedVideos[key] = prepareAnalysisVideo(
                        sourceVideo=eyeVideo.videoPath,
                        workFolder=workFolder,
                        participantId=eyeVideo.participantId,
                        eyeId=eyeVideo.eyeId,
                        rotate180=eyeVideo.rotate180,
                        testStartFrame=testStartFrame,
                        testDurationFrames=testDurationFrames,
                        sourceVideoSha256=sourceHash,
                    )
                if progress:
                    print(
                        f"Extracting {feature} for "
                        f"{eyeVideo.participantId}/{eyeVideo.eyeId}",
                        flush=True,
                    )
                samples, timingMetadata = timing[key]
                timingPath = featureOutput.parent / "frame_timestamps.csv"
                if not timingPath.exists():
                    writeEyeTiming(timingPath, samples, testStartFrame)
                extraction = extractOutput(
                    analysisVideo=preparedVideos[key],
                    sourceVideo=eyeVideo.videoPath,
                    outputFolder=featureOutput,
                    eyeId=eyeVideo.eyeId,
                    feature=feature,
                    rotate180=eyeVideo.rotate180,
                    testStartFrame=testStartFrame,
                    testDurationFrames=testDurationFrames,
                    batchSize=batchSize,
                    sourceVideoSha256=sourceHash,
                    extractorProvenance=extractorProvenance,
                    pupilKeypointCutoff=pupilKeypointCutoff,
                    executionConfig=executionConfig,
                    executionMetadata=executionMetadata,
                    randomSeed=randomSeed,
                    eyeTiming={**timingMetadata, "file": "../frame_timestamps.csv",
                               "sha256": sha256File(timingPath), "selected_sample_count": len(samples)},
                )

                results.append(
                    {
                        "participant": eyeVideo.participantId,
                        "eye": eyeVideo.eyeId,
                        "feature": feature,
                        "input": str(eyeVideo.videoPath),
                        "output": extraction["output"],
                        "reused": extraction["reused"],
                    }
                )

        return results
