"""Prepare reusable rotated or shortened eye videos with FFmpeg."""

import json
import os
import shutil
import subprocess
from pathlib import Path


def _manifestFor(
    sourceVideo,
    rotate180,
    testStartFrame,
    testDurationFrames,
    sourceVideoSha256=None,
):
    """Return source identity and transform settings for a prepared video."""
    sourceStat = sourceVideo.stat()
    return {
        "schema": 1,
        "source": str(sourceVideo),
        "source_size": sourceStat.st_size,
        "source_mtime_ns": sourceStat.st_mtime_ns,
        "source_sha256": sourceVideoSha256,
        "rotate_180": rotate180,
        "test_start_frame": testStartFrame,
        "test_duration_frames": testDurationFrames,
    }


def _readManifest(path):
    """Read a preparation manifest, returning ``None`` when unavailable."""
    try:
        with path.open(encoding="utf-8") as manifestFile:
            return json.load(manifestFile)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None


def prepareAnalysisVideo(
    sourceVideo,
    workFolder,
    participantId,
    eyeId,
    rotate180=False,
    testStartFrame=0,
    testDurationFrames=None,
    overwrite=False,
    sourceVideoSha256=None,
):
    """Return a source video or a cached FFmpeg-prepared analysis video.

    Eye0 rotation and optional bounded-test clipping are applied in
    ``workFolder``. Source identity and transform settings control safe reuse;
    the returned path always points to the video that Pylids should analyze.
    """
    sourceVideo = Path(sourceVideo).resolve()
    if not sourceVideo.is_file():
        raise FileNotFoundError(f"Source video not found: {sourceVideo}")
    if not isinstance(testStartFrame, int) or testStartFrame < 0:
        raise ValueError("testStartFrame must be a nonnegative integer")
    if (testDurationFrames is not None and
            (not isinstance(testDurationFrames, int) or testDurationFrames < 1)):
        raise ValueError("testDurationFrames must be a positive integer")
    isTest = testStartFrame != 0 or testDurationFrames is not None
    if not rotate180 and not isTest:
        return sourceVideo

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(
            "FFmpeg is required to rotate eye0 videos or create short test clips"
        )

    preparedFolder = Path(workFolder).resolve() / participantId / eyeId
    preparedFolder.mkdir(parents=True, exist_ok=True)
    preparedVideo = preparedFolder / "analysis.mp4"
    temporaryVideo = preparedFolder / "analysis.partial.mp4"
    manifestPath = preparedFolder / "analysis.json"
    expectedManifest = _manifestFor(
        sourceVideo,
        rotate180,
        testStartFrame,
        testDurationFrames,
        sourceVideoSha256,
    )

    if (
        not overwrite
        and preparedVideo.is_file()
        and preparedVideo.stat().st_size > 0
        and _readManifest(manifestPath) == expectedManifest
    ):
        return preparedVideo
    temporaryVideo.unlink(missing_ok=True)
    command = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(sourceVideo),
    ]
    filters = []
    if isTest:
        # Frame-based trim is exact for decoded frames; resetting timestamps
        # keeps the prepared clip independent of the container's nominal FPS.
        trim = f"trim=start_frame={testStartFrame}"
        if testDurationFrames is not None:
            trim += f":end_frame={testStartFrame + testDurationFrames}"
        filters.extend([trim, "setpts=PTS-STARTPTS"])
    if rotate180:
        filters.extend(["hflip", "vflip"])
    if filters:
        command.extend(["-vf", ",".join(filters)])
    command.extend(
        [
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "20",
            "-preset",
            "veryfast",
            "-movflags",
            "+faststart",
            str(temporaryVideo),
        ]
    )

    try:
        completed = subprocess.run(
            command,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if completed.returncode != 0:
            details = completed.stderr.strip() or "no FFmpeg error output"
            raise RuntimeError(
                f"FFmpeg could not prepare {sourceVideo}: {details}"
            )
        if not temporaryVideo.is_file() or temporaryVideo.stat().st_size == 0:
            raise RuntimeError(f"FFmpeg did not create an analysis video: {sourceVideo}")
        os.replace(temporaryVideo, preparedVideo)
        temporaryManifest = manifestPath.with_suffix(".partial.json")
        with temporaryManifest.open("w", encoding="utf-8") as manifestFile:
            json.dump(expectedManifest, manifestFile, indent=2)
            manifestFile.write("\n")
        os.replace(temporaryManifest, manifestPath)
    except Exception:
        temporaryVideo.unlink(missing_ok=True)
        manifestPath.with_suffix(".partial.json").unlink(missing_ok=True)
        raise

    return preparedVideo
