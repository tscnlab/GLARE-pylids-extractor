"""Prepare reusable rotated or shortened eye videos with FFmpeg."""

import json
import os
import shutil
import subprocess
from pathlib import Path


def _manifestFor(
    sourceVideo,
    rotate180,
    testDurationSeconds,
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
        "test_duration_seconds": testDurationSeconds,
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
    testDurationSeconds=None,
    overwrite=False,
    sourceVideoSha256=None,
):
    """Return a source video or a cached FFmpeg-prepared analysis video.

    Eye0 rotation and optional leading-duration clipping are applied in
    ``workFolder``. Source identity and transform settings control safe reuse;
    the returned path always points to the video that Pylids should analyze.
    """
    sourceVideo = Path(sourceVideo).resolve()
    if not sourceVideo.is_file():
        raise FileNotFoundError(f"Source video not found: {sourceVideo}")
    if testDurationSeconds is not None and testDurationSeconds <= 0:
        raise ValueError("testDurationSeconds must be greater than zero")
    if not rotate180 and testDurationSeconds is None:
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
        testDurationSeconds,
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
    if testDurationSeconds is not None:
        command.extend(["-t", format(testDurationSeconds, "g")])
    if rotate180:
        command.extend(["-vf", "hflip,vflip"])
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
