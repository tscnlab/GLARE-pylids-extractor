"""Extract, validate, and persist one versioned Pylids feature bundle."""

import importlib.metadata
from contextlib import nullcontext
import json
import numpy as np
import os
import tempfile
from pathlib import Path

from pylidsPipeline import __version__
from pylidsPipeline.bundle import (
    buildQc,
    exportSchemaVersion,
    ffmpegVersion,
    manifestFile,
    publicationArrays,
    npzFile,
    qcFile,
    runtimeMetadata,
    sha256File,
    utcNow,
    validateNpzArchive,
    videoMetadata,
    writeJsonAtomic,
)
from pylidsPipeline.provenance import getExtractorProvenance
from pylidsPipeline.pupil import (
    configuredPupilFit, defaultPupilKeypointCutoff, pupilFitConfig,
    pupilFitSoftware, validatePupilCutoff,
)
from pylidsPipeline.runtime import configuredInference


modelNames = {
    "eyelid": "pytorch-eyelid-v1",
    "pupil": "pytorch-pupil-v1",
}


def _loadPylids():
    """Import and return the pinned Pylids implementation for a fresh export."""
    import pylids

    return pylids


def _packageVersion(packageName):
    """Return an installed package version, or ``None`` when unavailable."""
    try:
        return importlib.metadata.version(packageName)
    except importlib.metadata.PackageNotFoundError:
        return None


def _packageSource(packageName):
    """Return direct URL and revision metadata for an installed package."""
    try:
        directUrl = importlib.metadata.distribution(packageName).read_text(
            "direct_url.json"
        )
        if not directUrl:
            return None
        source = json.loads(directUrl)
    except (importlib.metadata.PackageNotFoundError, json.JSONDecodeError):
        return None
    vcsInfo = source.get("vcs_info", {})
    return {
        "url": source.get("url"),
        "revision": vcsInfo.get("commit_id") or vcsInfo.get("requested_revision"),
    }


def _extractionConfig(
    feature,
    eyeId,
    batchSize,
    rotate180,
    testStartFrame,
    testDurationFrames,
    extractorProvenance,
    pupilKeypointCutoff,
    executionConfig=None,
):
    """Return the complete reproducible configuration for one feature export."""
    config = {
        "feature": feature,
        "model": modelNames[feature],
        "eye_id": eyeId,
        "batch_size": batchSize,
        "rotate_180": bool(rotate180),
        "test_start_frame": testStartFrame,
        "test_duration_frames": testDurationFrames,
        "estimate_pupils": True,
        "estimate_eyelids": True,
        "contract_version": exportSchemaVersion,
        "extractor_release": extractorProvenance,
    }
    if feature == "pupil":
        config["pupil_fit"] = pupilFitConfig(pupilKeypointCutoff)
    if executionConfig is not None:
        config["execution"] = executionConfig
    return config


def extractOutput(
    analysisVideo,
    outputFolder,
    eyeId,
    feature,
    sourceVideo=None,
    rotate180=False,
    testStartFrame=0,
    testDurationFrames=None,
    batchSize=8,
    sourceVideoSha256=None,
    extractorProvenance=None,
    pupilKeypointCutoff=defaultPupilKeypointCutoff,
    executionConfig=None,
    executionMetadata=None,
    eyeTiming=None,
    randomSeed=None,
):
    """Create one validated Pylids NPZ, QC, and manifest bundle.

    ``analysisVideo`` is the prepared model input while ``sourceVideo`` retains
    raw-data identity. Eye, feature, batch, rotation, and bounded-test inputs
    and the pupil keypoint fitting cutoff are recorded in the manifest.
    Optional production execution settings enter cache identity, while observed
    GPU/runner metadata is recorded separately. Return the completed manifest and NPZ path.
    """
    if feature not in modelNames:
        raise ValueError(f"Unknown Pylids feature: {feature}")
    if eyeId not in ("eye0", "eye1"):
        raise ValueError("eyeId must be eye0 or eye1")
    if batchSize < 1:
        raise ValueError("batchSize must be at least one")
    pupilKeypointCutoff = validatePupilCutoff(pupilKeypointCutoff)
    if not isinstance(testStartFrame, int) or testStartFrame < 0:
        raise ValueError("testStartFrame must be a nonnegative integer")
    if (testDurationFrames is not None and
            (not isinstance(testDurationFrames, int) or testDurationFrames < 1)):
        raise ValueError("testDurationFrames must be a positive integer")

    analysisVideo = Path(analysisVideo).resolve()
    sourceVideo = (
        Path(sourceVideo).resolve()
        if sourceVideo is not None
        else analysisVideo
    )
    outputFolder = Path(outputFolder).resolve()
    if not analysisVideo.is_file():
        raise FileNotFoundError(f"Analysis video not found: {analysisVideo}")
    if not sourceVideo.is_file():
        raise FileNotFoundError(f"Source video not found: {sourceVideo}")

    if extractorProvenance is None:
        extractorProvenance = getExtractorProvenance()
    isTest = testStartFrame != 0 or testDurationFrames is not None
    if sourceVideoSha256 is None and not isTest:
        sourceVideoSha256 = sha256File(sourceVideo)
    sourceStat = sourceVideo.stat()
    inputIdentity = {
        "size_bytes": sourceStat.st_size,
        "modified_time_ns": sourceStat.st_mtime_ns,
        "sha256": sourceVideoSha256,
        "sha256_scope": (
            "full_file"
            if sourceVideoSha256 is not None
            else "not_computed_for_short_test"
        ),
    }
    extractionConfig = _extractionConfig(
        feature,
        eyeId,
        batchSize,
        rotate180,
        testStartFrame,
        testDurationFrames,
        extractorProvenance,
        pupilKeypointCutoff,
        executionConfig,
    )
    outputFile = outputFolder / npzFile
    if any((outputFolder / name).exists() for name in (npzFile, qcFile, manifestFile)):
        raise FileExistsError(f"Export already exists: {outputFolder}. Use a new output folder.")

    from pylidsPipeline.source_qc import terminalEditListSources

    extractionConfig["random_seed"] = randomSeed
    extractionConfig["recover_terminal_edit_list"] = sourceVideoSha256 in terminalEditListSources
    sourceMetadata = videoMetadata(sourceVideo)
    analysisMetadata = videoMetadata(analysisVideo)
    analysisHash = (
        sourceVideoSha256
        if analysisVideo == sourceVideo and sourceVideoSha256 is not None
        else sha256File(analysisVideo)
    )
    outputFolder.parent.mkdir(parents=True, exist_ok=True)
    pylids = _loadPylids()

    with tempfile.TemporaryDirectory(
        prefix=f".{feature}-pylids-",
        dir=outputFolder.parent,
    ) as temporaryDirectory:
        temporaryFolder = Path(temporaryDirectory)
        fitContext = configuredPupilFit(pupilKeypointCutoff) if feature == "pupil" else nullcontext()
        inferenceContext = (configuredInference(executionConfig, executionMetadata or {}, batchSize)
                            if executionConfig is not None else nullcontext())
        with fitContext, inferenceContext as executionEvidence:
            outputData = pylids.analyze_video(
                eye_vid=str(analysisVideo),
                model_name=modelNames[feature],
                batch_sz=batchSize,
                eye_id=int(eyeId.removeprefix("eye")),
                estimate_pupils=True,
                estimate_eyelids=True,
                dest_folder=str(temporaryFolder),
                save_dlc_output=False,
                save_vid=False,
                save_npz=True,
            )
        temporaryNpz = temporaryFolder / npzFile
        if not temporaryNpz.is_file():
            raise RuntimeError(
                f"Pylids completed without creating the expected file: {temporaryNpz}"
            )
        validateNpzArchive(temporaryNpz)

        qc = buildQc(outputData, feature)
        if eyeTiming is not None and qc["frame_count"] != eyeTiming["selected_sample_count"]:
            raise RuntimeError("Prediction rows do not match the original eye timestamp samples; no bundle published")
        if qc["frame_count"] != analysisMetadata["frame_count"]:
            raise RuntimeError("Prediction rows do not match analysis video frame count; no bundle published")
        if qc["integrity_status"] != "pass":
            problems = "; ".join(qc["integrity_problems"])
            raise RuntimeError(f"Pylids produced an invalid export: {problems}")
        outputData = publicationArrays(outputData, feature, testStartFrame, sourceVideoSha256)
        np.savez(temporaryNpz, **outputData)
        validateNpzArchive(temporaryNpz)
        qc = buildQc(outputData, feature)
        temporaryQc = temporaryFolder / qcFile
        writeJsonAtomic(qc, temporaryQc)

        manifest = {
            "participant_id": outputFolder.parent.parent.name,
            "eye_timing": eyeTiming,
            "source_qc_scope": "Hash-matched known findings only; not a complete corruption scan",
            "export_schema_version": exportSchemaVersion,
            "export_id": f"pylids-{feature}",
            "operation": "extraction",
            "extractor": "glare-pylids-extractor",
            "extractor_version": __version__,
            "extractor_release": extractorProvenance,
            "pylids_version": _packageVersion("pylids"),
            "pylids_source": _packageSource("pylids"),
            "deeplabcut_version": _packageVersion("deeplabcut"),
            "torch_version": _packageVersion("torch"),
            "numpy_version": _packageVersion("numpy"),
            "opencv_version": _packageVersion("opencv-python"),
            "runtime": runtimeMetadata(),
            "ffmpeg_version": ffmpegVersion(),
            "feature": feature,
            "model_id": modelNames[feature],
            "eye_id": eyeId,
            "source_video_file": sourceVideo.name,
            "input_video_sha256": sourceVideoSha256,
            "input_video_identity": inputIdentity,
            "source_video": sourceMetadata,
            "analysis_video": {
                **analysisMetadata,
                "sha256": analysisHash,
            },
            "extraction_config": extractionConfig,
            "npz_file": npzFile,
            "npz_sha256": sha256File(temporaryNpz),
            "qc_file": qcFile,
            "qc_sha256": sha256File(temporaryQc),
            "generated_at": utcNow(),
            "reused": False,
        }
        if feature == "pupil":
            manifest["pupil_fit_software"] = pupilFitSoftware()
        if executionConfig is not None:
            manifest["execution_runtime"] = executionEvidence

        current = sourceVideo.stat()
        if current.st_size != sourceStat.st_size or current.st_mtime_ns != sourceStat.st_mtime_ns:
            raise RuntimeError("Source video changed during extraction; no bundle published")
        outputFolder.mkdir(parents=True, exist_ok=True)
        (outputFolder / manifestFile).unlink(missing_ok=True)
        os.replace(temporaryNpz, outputFile)
        os.replace(temporaryQc, outputFolder / qcFile)
        writeJsonAtomic(manifest, outputFolder / manifestFile)

    result = manifest.copy()
    result.update({"output": str(outputFile), "reused": False})
    return result
