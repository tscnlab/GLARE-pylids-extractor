"""Export observed Pupil eye-clock samples without interpolation or FPS timing."""

import csv
import json
from pathlib import Path

import numpy as np

from pylidsPipeline.bundle import sha256File


def readEyeTiming(video, eye, start=0, duration=None):
    """Read native eye timestamps and recording-clock metadata for a source video.

    Return selected original samples and a portable provenance dictionary.
    Missing files, non-monotonic samples and out-of-range test bounds fail.
    """
    recording = Path(video).parent
    timestampFile = recording / f"{eye}_timestamps.npy"
    infoFile = recording / "info.player.json"
    timestamps = np.load(timestampFile, allow_pickle=False)
    if timestamps.ndim != 1 or not len(timestamps) or not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
        raise ValueError(f"Expected finite, strictly increasing eye timestamps: {timestampFile}")
    info = json.loads(infoFile.read_text(encoding="utf-8"))
    offset = float(info["start_time_system_s"]) - float(info["start_time_synced_s"])
    if not np.isfinite(offset):
        raise ValueError("The recording-clock offset must be finite")
    selected = timestamps[start:None if duration is None else start + duration]
    if not len(selected):
        raise ValueError("Test starts outside the eye timestamp samples")
    return selected, {
        "recording_id": recording.name,
        "timestamp_file": timestampFile.name,
        "timestamp_sha256": sha256File(timestampFile),
        "recording_info_sha256": sha256File(infoFile),
        "source_sample_count": len(timestamps),
        "clock": "Pupil synchronized monotonic clock, seconds",
        "system_time_offset_s": offset,
        "system_time_definition": "Unix seconds = pupil_timestamp + system_time_offset_s",
    }


def writeEyeTiming(path, timestamps, start):
    """Write one original frame index and round-trippable native timestamp per row."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Eye timing already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("frame_index", "pupil_timestamp"))
        writer.writerows((start + index, repr(float(value))) for index, value in enumerate(timestamps))
