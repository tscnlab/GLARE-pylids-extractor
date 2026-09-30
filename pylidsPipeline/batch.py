"""Coordinate discovery, preprocessing, and Pylids feature extraction."""

import sys
from pathlib import Path

from pylidsPipeline.bundle import sha256File
from pylidsPipeline.discovery import discoverEyeVideos
from pylidsPipeline.extraction import extractOutput
from pylidsPipeline.preprocessing import prepareAnalysisVideo
from pylidsPipeline.provenance import (
    getExtractorProvenance,
    requireReleasedCheckout,
)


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
    testDurationSeconds=None,
    overwrite=False,
    progress=True,
    requireRelease=False,
):
    """Extract requested Pylids features from one or more participant folders.

    ``dataFolders`` identifies participants or recursive participant roots and
    ``outputFolder`` receives eye/feature bundles. Prepared video clips and
    source hashes are shared across requested features. The returned list has
    one result dictionary per participant, eye, and feature.
    """
    features = _normalizeFeatures(features)
    if batchSize < 1:
        raise ValueError("batchSize must be at least one")
    if testDurationSeconds is not None and testDurationSeconds <= 0:
        raise ValueError("testDurationSeconds must be greater than zero")

    extractorProvenance = getExtractorProvenance()
    if requireRelease:
        requireReleasedCheckout(extractorProvenance)

    eyeVideos = discoverEyeVideos(dataFolders, recursive=recursive)
    outputFolder = Path(outputFolder).resolve()
    workFolder = (
        Path(workFolder).resolve()
        if workFolder is not None
        else outputFolder / ".pylids-work"
    )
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
            if testDurationSeconds is None:
                if key not in sourceHashes:
                    sourceHashes[key] = sha256File(eyeVideo.videoPath)
                sourceHash = sourceHashes[key]
            if key not in preparedVideos:
                if progress:
                    action = "Rotating" if eyeVideo.rotate180 else "Preparing"
                    suffix = (
                        f" (first {testDurationSeconds:g} seconds)"
                        if testDurationSeconds is not None
                        else ""
                    )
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
                    testDurationSeconds=testDurationSeconds,
                    overwrite=overwrite,
                    sourceVideoSha256=sourceHash,
                )
            if progress:
                print(
                    f"Extracting {feature} for "
                    f"{eyeVideo.participantId}/{eyeVideo.eyeId}",
                    flush=True,
                )
            extraction = extractOutput(
                analysisVideo=preparedVideos[key],
                sourceVideo=eyeVideo.videoPath,
                outputFolder=featureOutput,
                eyeId=eyeVideo.eyeId,
                feature=feature,
                rotate180=eyeVideo.rotate180,
                testDurationSeconds=testDurationSeconds,
                batchSize=batchSize,
                overwrite=overwrite,
                sourceVideoSha256=sourceHash,
                extractorProvenance=extractorProvenance,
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
