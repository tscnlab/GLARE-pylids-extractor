import sys
from pathlib import Path

from pylidsPipeline.discovery import discoverEyeVideos
from pylidsPipeline.extraction import extractOutput
from pylidsPipeline.preprocessing import prepareAnalysisVideo


featureOrder = ("eyelid", "pupil")


def _normalizeFeatures(features):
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
):
    features = _normalizeFeatures(features)
    if batchSize < 1:
        raise ValueError("batchSize must be at least one")
    if testDurationSeconds is not None and testDurationSeconds <= 0:
        raise ValueError("testDurationSeconds must be greater than zero")

    eyeVideos = discoverEyeVideos(dataFolders, recursive=recursive)
    outputFolder = Path(outputFolder).resolve()
    workFolder = (
        Path(workFolder).resolve()
        if workFolder is not None
        else outputFolder / ".pylids-work"
    )
    preparedVideos = {}
    results = []

    for feature in features:
        for eyeVideo in eyeVideos:
            featureOutput = (
                outputFolder
                / eyeVideo.participantId
                / eyeVideo.eyeId
                / feature
            )
            completedOutput = featureOutput / "dlc_annotation.npz"
            if completedOutput.is_file() and not overwrite:
                extraction = {
                    "output": str(completedOutput),
                    "reused": True,
                }
            else:
                key = (eyeVideo.participantId, eyeVideo.eyeId)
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
                    )
                if progress:
                    print(
                        f"Extracting {feature} for "
                        f"{eyeVideo.participantId}/{eyeVideo.eyeId}",
                        flush=True,
                    )
                extraction = extractOutput(
                    analysisVideo=preparedVideos[key],
                    outputFolder=featureOutput,
                    eyeId=eyeVideo.eyeId,
                    feature=feature,
                    batchSize=batchSize,
                    overwrite=overwrite,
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
