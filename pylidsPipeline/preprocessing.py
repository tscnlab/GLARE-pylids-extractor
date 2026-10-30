"""Prepare temporary rotated or shortened eye videos with FFmpeg."""

import os
import shutil
import subprocess
from pathlib import Path

from pylidsPipeline.source_qc import terminalEditListSources


def prepareAnalysisVideo(
    sourceVideo,
    workFolder,
    participantId,
    eyeId,
    rotate180=False,
    testStartFrame=0,
    testDurationFrames=None,
    sourceVideoSha256=None,
):
    """Return the unchanged source or a temporary FFmpeg-prepared analysis video.

    Eye0 rotation and optional bounded-test clipping are applied in
    ``workFolder``. The batch caller shares it between feature passes and
    removes default scratch storage after extraction.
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
    recoverTerminal = sourceVideoSha256 in terminalEditListSources
    if not rotate180 and not isTest and not recoverTerminal:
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
    temporaryVideo.unlink(missing_ok=True)
    command = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
    ]
    if recoverTerminal:
        command.extend(["-ignore_editlist", "1"])
    command.extend(["-i", str(sourceVideo)])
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
    if not filters:
        # Eye1 recovery only remuxes the original JPEG packets; no re-encoding.
        command.extend(["-an", "-c:v", "copy", "-use_editlist", "0", str(temporaryVideo)])
    else:
        command.extend([
            "-an", "-c:v", "libx264", "-crf", "20", "-preset", "veryfast",
            "-movflags", "+faststart", str(temporaryVideo),
        ])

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
    except Exception:
        temporaryVideo.unlink(missing_ok=True)
        raise

    return preparedVideo
