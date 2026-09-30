"""Discover complete, unambiguous Pupil Labs eye-video pairs."""

import stat
from dataclasses import dataclass
from pathlib import Path


eyeFileNames = ("eye0.mp4", "eye1.mp4")


@dataclass(frozen=True)
class EyeVideo:
    """Describe one participant eye video and its required rotation."""

    participantId: str
    eyeId: str
    videoPath: Path
    rotate180: bool


def _normalizeFolders(dataFolders):
    """Resolve input folders and return a validated non-empty tuple."""
    if isinstance(dataFolders, (str, Path)):
        dataFolders = (dataFolders,)
    folders = tuple(Path(folder).resolve() for folder in dataFolders)
    if not folders:
        raise ValueError("At least one data folder is required")
    for folder in folders:
        if not folder.is_dir():
            raise NotADirectoryError(f"Data folder not found: {folder}")
    return folders


def _isHidden(path, root):
    """Return whether a path or any relative parent is hidden."""
    current = root
    for part in path.relative_to(root).parts:
        current = current / part
        if part.startswith("."):
            return True
        attributes = getattr(current.stat(), "st_file_attributes", 0)
        if attributes & getattr(stat, "FILE_ATTRIBUTE_HIDDEN", 0):
            return True
    return False


def _findEyeVideos(root):
    """Return deterministically sorted visible eye0/eye1 videos below a root."""
    return sorted(
        (
            path
            for path in root.rglob("*")
            if path.is_file()
            and not _isHidden(path, root)
            and path.name.casefold() in eyeFileNames
        ),
        key=lambda path: str(path).casefold(),
    )


def _validateParticipants(participants):
    """Validate complete eye pairs and return normalized ``EyeVideo`` records."""
    if not participants:
        raise FileNotFoundError("No eye0.mp4 or eye1.mp4 files were found")

    discovered = []
    for participantId in sorted(participants, key=str.casefold):
        eyePaths = participants[participantId]
        missing = [eye for eye in eyeFileNames if not eyePaths.get(eye)]
        duplicates = {
            eye: paths for eye, paths in eyePaths.items() if len(paths) > 1
        }
        if missing:
            raise FileNotFoundError(
                f"Participant {participantId} is missing: {', '.join(missing)}"
            )
        if duplicates:
            details = "; ".join(
                f"{eye}: {', '.join(str(path) for path in paths)}"
                for eye, paths in sorted(duplicates.items())
            )
            raise ValueError(
                f"Participant {participantId} has multiple matching eye videos. "
                f"{details}"
            )

        for eyeFileName in eyeFileNames:
            eyeId = Path(eyeFileName).stem
            discovered.append(
                EyeVideo(
                    participantId=participantId,
                    eyeId=eyeId,
                    videoPath=eyePaths[eyeFileName][0],
                    rotate180=eyeId == "eye0",
                )
            )
    return discovered


def discoverEyeVideos(dataFolders, recursive=False):
    """Find exactly one eye0.mp4 and eye1.mp4 for each participant.

    ``dataFolders`` may identify participants directly or roots whose first
    directory level supplies participant IDs when ``recursive`` is true. The
    returned records are sorted and include the eye0 rotation requirement.
    """
    folders = _normalizeFolders(dataFolders)
    participants = {}

    for folder in folders:
        videos = _findEyeVideos(folder)
        if not videos:
            raise FileNotFoundError(
                f"No eye0.mp4 or eye1.mp4 files found below data folder: {folder}"
            )

        for videoPath in videos:
            relativeParts = videoPath.relative_to(folder).parts
            if recursive and len(relativeParts) > 1:
                participantId = relativeParts[0]
            else:
                participantId = folder.name
            eyeFileName = videoPath.name.casefold()
            participant = participants.setdefault(participantId, {})
            participant.setdefault(eyeFileName, []).append(videoPath)

    return _validateParticipants(participants)
