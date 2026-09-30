"""Validate Pylids arrays and provide bundle QC and integrity helpers."""

import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


exportSchemaVersion = "1.1.0"
npzFile = "dlc_annotation.npz"
qcFile = "qc.json"
manifestFile = "manifest.json"
lowConfidenceThreshold = 0.5


def sha256File(path, chunkSize=1024 * 1024):
    """Return the SHA-256 digest of a file read in configurable chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as sourceFile:
        for chunk in iter(lambda: sourceFile.read(chunkSize), b""):
            digest.update(chunk)
    return digest.hexdigest()


def writeJsonAtomic(value, path):
    """Serialize a JSON-compatible value and atomically replace the target."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporaryPath = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporaryPath.write_text(
            json.dumps(value, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporaryPath, path)
    finally:
        temporaryPath.unlink(missing_ok=True)


def utcNow():
    """Return the current timezone-aware UTC time in ISO 8601 format."""
    return datetime.now(timezone.utc).isoformat()


def runtimeMetadata():
    """Return portable Python and operating-system runtime metadata."""
    return {
        "python": platform.python_version(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
    }


def ffmpegVersion():
    """Return FFmpeg's version banner, or ``None`` when it is unavailable."""
    executable = shutil.which("ffmpeg")
    if executable is None:
        return None
    try:
        completed = subprocess.run(
            [executable, "-version"],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    output = completed.stdout.strip().splitlines()
    return output[0] if completed.returncode == 0 and output else None


def videoMetadata(path):
    """Read a video and return normalized dimensions and timing metadata."""
    import cv2

    path = Path(path)
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {path}")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frameCount = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()

    fps = fps if math.isfinite(fps) and fps > 0 else None
    frameCount = frameCount if frameCount > 0 else None
    return {
        "fps": fps,
        "frame_count": frameCount,
        "frame_width": width if width > 0 else None,
        "frame_height": height if height > 0 else None,
        "duration_s": frameCount / fps if frameCount and fps else None,
    }


def validateNpzArchive(path):
    """Raise when a Pylids NPZ is unreadable, corrupt, or contains no arrays."""
    path = Path(path)
    if not zipfile.is_zipfile(path):
        raise ValueError(f"Pylids output is not a readable NPZ archive: {path}")
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError(f"Pylids output contains a corrupt archive member: {path}")
        if not any(name.endswith(".npy") for name in archive.namelist()):
            raise ValueError(f"Pylids output does not contain any arrays: {path}")


def _finiteStatistics(array):
    """Return finite-value counts for a numeric array, or no metrics otherwise."""
    array = np.asarray(array)
    if array.dtype.kind not in "biufc":
        return {}
    values = array.astype(float, copy=False).reshape(-1)
    finite = np.isfinite(values)
    finiteCount = int(finite.sum())
    return {
        "value_count": int(values.size),
        "finite_value_count": finiteCount,
        "finite_fraction": finiteCount / values.size if values.size else None,
    }


def _arraySummary(value):
    """Return shape, dtype, and finite-value metadata for one array-like value."""
    array = np.asarray(value)
    return {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        **_finiteStatistics(array),
    }


def _meanOrNone(values):
    """Return the mean of finite values, or ``None`` when none exist."""
    values = np.asarray(values, dtype=float)
    finiteValues = values[np.isfinite(values)]
    return float(finiteValues.mean()) if finiteValues.size else None


def _medianOrNone(values):
    """Return the median of finite values, or ``None`` when none exist."""
    values = np.asarray(values, dtype=float)
    finiteValues = values[np.isfinite(values)]
    return float(np.median(finiteValues)) if finiteValues.size else None


def _perFrameConfidence(outputData, frameCount):
    """Return mean DLC confidence per frame, using NaN for invalid input."""
    if "dlc_confidence" not in outputData:
        return np.full(frameCount, np.nan)
    confidence = np.asarray(outputData["dlc_confidence"], dtype=float)
    if confidence.ndim == 0 or confidence.shape[0] != frameCount:
        return np.full(frameCount, np.nan)
    confidence = confidence.reshape(frameCount, -1)
    result = np.full(frameCount, np.nan)
    for frameIndex, frameValues in enumerate(confidence):
        finiteValues = frameValues[np.isfinite(frameValues)]
        if finiteValues.size:
            result[frameIndex] = finiteValues.mean()
    return result


def _allFiniteByFrame(value, frameCount):
    """Return a mask indicating frames whose values are all finite."""
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return np.zeros(frameCount, dtype=bool)
    if array.ndim == 0 or array.shape[0] != frameCount:
        return np.zeros(frameCount, dtype=bool)
    return np.isfinite(array.reshape(frameCount, -1)).all(axis=1)


def _positiveByFrame(value, frameCount):
    """Return a mask indicating frames whose values are finite and positive."""
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return np.zeros(frameCount, dtype=bool)
    if array.ndim == 0 or array.shape[0] != frameCount:
        return np.zeros(frameCount, dtype=bool)
    array = array.reshape(frameCount, -1)
    return np.isfinite(array).all(axis=1) & (array > 0).all(axis=1)


def _ellipseValid(outputData, frameCount):
    """Return a mask of geometrically valid pupil ellipses for each frame."""
    if "ellipse" in outputData:
        ellipses = np.asarray(outputData["ellipse"], dtype=object)
        if ellipses.ndim == 0 or ellipses.shape[0] != frameCount:
            return np.zeros(frameCount, dtype=bool)
        valid = []
        for ellipse in ellipses:
            if not isinstance(ellipse, dict):
                valid.append(False)
                continue
            centerValid = _allFiniteByFrame([ellipse.get("center")], 1)[0]
            axesValid = _positiveByFrame([ellipse.get("axes")], 1)[0]
            angleValid = _allFiniteByFrame([ellipse.get("angle")], 1)[0]
            valid.append(bool(centerValid and axesValid and angleValid))
        return np.asarray(valid, dtype=bool)

    if "ellipse_center" in outputData and "ellipse_axes" in outputData:
        return _allFiniteByFrame(
            outputData["ellipse_center"], frameCount
        ) & _positiveByFrame(outputData["ellipse_axes"], frameCount)
    return np.zeros(frameCount, dtype=bool)


def _requiredArrays(feature, outputData):
    """Return array names required to validate the selected feature output."""
    required = ["dlc_kpts_x", "dlc_kpts_y", "dlc_confidence"]
    if feature == "eyelid":
        required.extend(["eyelid_up_y", "eyelid_lo_y", "eyelid_x"])
    else:
        required.extend(["confidence", "norm_pos", "diameter"])
        if "ellipse" not in outputData:
            required.extend(["ellipse_center", "ellipse_axes"])
    return required


def buildQc(outputData, feature):
    """Validate Pylids output arrays and return integrity and quality metrics."""
    if feature not in ("eyelid", "pupil"):
        raise ValueError(f"Unknown Pylids feature: {feature}")
    if not isinstance(outputData, dict):
        raise ValueError("Pylids did not return an array dictionary")

    arrays = {name: np.asarray(value) for name, value in outputData.items()}
    required = _requiredArrays(feature, arrays)
    missing = [name for name in required if name not in arrays]
    frameCounts = {
        name: int(array.shape[0])
        for name, array in arrays.items()
        if array.ndim > 0
    }
    uniqueFrameCounts = sorted(set(frameCounts.values()))
    consistentFrameCounts = len(uniqueFrameCounts) == 1
    frameCount = uniqueFrameCounts[0] if consistentFrameCounts else 0
    integrityProblems = []
    if missing:
        integrityProblems.append(f"Missing required arrays: {', '.join(missing)}")
    if not arrays:
        integrityProblems.append("The export contains no arrays")
    if not consistentFrameCounts:
        integrityProblems.append("Array frame counts are inconsistent")
    if frameCount == 0:
        integrityProblems.append("The export contains zero frames")

    frameConfidence = _perFrameConfidence(arrays, frameCount)
    lowConfidence = np.isfinite(frameConfidence) & (
        frameConfidence < lowConfidenceThreshold
    )

    if feature == "eyelid":
        validFit = (
            _allFiniteByFrame(arrays.get("eyelid_up_y", []), frameCount)
            & _allFiniteByFrame(arrays.get("eyelid_lo_y", []), frameCount)
            & _allFiniteByFrame(arrays.get("eyelid_x", []), frameCount)
        )
    else:
        validFit = (
            _ellipseValid(arrays, frameCount)
            & _positiveByFrame(arrays.get("diameter", []), frameCount)
            & _allFiniteByFrame(arrays.get("norm_pos", []), frameCount)
        )

    validFitCount = int(validFit.sum())
    warnings = []
    if frameCount and validFitCount == 0:
        warnings.append(f"No valid {feature} fits were produced")
    if frameCount and not np.isfinite(frameConfidence).any():
        warnings.append("No finite DLC confidence values were produced")

    return {
        "qc_schema_version": "1.0.0",
        "integrity_status": "fail" if integrityProblems else "pass",
        "quality_status": "warning" if warnings else "pass",
        "feature": feature,
        "frame_count": frameCount,
        "array_count": len(arrays),
        "array_frame_counts": frameCounts,
        "consistent_frame_counts": consistentFrameCounts,
        "required_arrays": required,
        "missing_required_arrays": missing,
        "array_summaries": {
            name: _arraySummary(array) for name, array in sorted(arrays.items())
        },
        "mean_dlc_confidence": _meanOrNone(frameConfidence),
        "median_dlc_confidence": _medianOrNone(frameConfidence),
        "low_confidence_threshold": lowConfidenceThreshold,
        "low_confidence_frame_count": int(lowConfidence.sum()),
        "low_confidence_fraction": (
            float(lowConfidence.sum() / frameCount) if frameCount else None
        ),
        "valid_fit_frame_count": validFitCount,
        "invalid_fit_frame_count": frameCount - validFitCount,
        "valid_fit_fraction": validFitCount / frameCount if frameCount else None,
        "integrity_problems": integrityProblems,
        "warnings": warnings,
    }


def readManifest(outputFolder):
    """Read a bundle manifest dictionary, returning empty data when invalid."""
    try:
        return json.loads(
            (Path(outputFolder) / manifestFile).read_text(encoding="utf-8")
        )
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}


def matchingExport(outputFolder, inputIdentity, extractionConfig, extractorVersion):
    """Return a verified matching Pylids manifest, or ``None``."""
    outputFolder = Path(outputFolder)
    paths = {
        "npz": outputFolder / npzFile,
        "qc": outputFolder / qcFile,
        "manifest": outputFolder / manifestFile,
    }
    if not all(path.is_file() for path in paths.values()):
        return None

    manifest = readManifest(outputFolder)
    if not isinstance(manifest, dict):
        return None
    try:
        matches = (
            manifest.get("export_schema_version") == exportSchemaVersion
            and manifest.get("extractor_version") == extractorVersion
            and manifest.get("input_video_identity") == inputIdentity
            and manifest.get("extraction_config") == extractionConfig
            and manifest.get("npz_sha256") == sha256File(paths["npz"])
            and manifest.get("qc_sha256") == sha256File(paths["qc"])
        )
    except OSError:
        return None
    if not matches:
        return None

    try:
        qc = json.loads(paths["qc"].read_text(encoding="utf-8"))
        validateNpzArchive(paths["npz"])
    except (OSError, json.JSONDecodeError, ValueError, zipfile.BadZipFile):
        return None
    if not isinstance(qc, dict) or qc.get("integrity_status") != "pass":
        return None
    return manifest
