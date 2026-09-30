"""Tests for portable Pupil Labs eye-video discovery."""

import tempfile
import unittest
from pathlib import Path

from pylidsPipeline.discovery import discoverEyeVideos


def createEyePair(folder):
    """Create empty eye0 and eye1 video placeholders below a folder."""
    folder.mkdir(parents=True)
    eye0 = folder / "eye0.mp4"
    eye1 = folder / "eye1.mp4"
    eye0.touch()
    eye1.touch()
    return eye0, eye1


class EyeVideoDiscoveryTests(unittest.TestCase):
    """Verify eye-pair discovery, participant IDs, and ambiguity errors."""

    def test_discovers_nested_eye_pair_for_one_participant(self):
        """Direct participant mode finds a complete nested eye pair."""
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            participant = Path(temporaryDirectory) / "300"
            eye0, eye1 = createEyePair(participant / "session" / "000")

            discovered = discoverEyeVideos(participant)

            self.assertEqual(
                [(item.participantId, item.eyeId, item.videoPath) for item in discovered],
                [("300", "eye0", eye0.resolve()), ("300", "eye1", eye1.resolve())],
            )
            self.assertTrue(discovered[0].rotate180)
            self.assertFalse(discovered[1].rotate180)

    def test_accepts_multiple_selected_participant_folders(self):
        """Multiple explicitly selected participant folders are accepted."""
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            root = Path(temporaryDirectory)
            first = root / "300"
            second = root / "301"
            createEyePair(first / "capture")
            createEyePair(second)

            discovered = discoverEyeVideos([first, second])

            self.assertEqual(
                [(item.participantId, item.eyeId) for item in discovered],
                [("300", "eye0"), ("300", "eye1"), ("301", "eye0"), ("301", "eye1")],
            )

    def test_recursive_mode_uses_first_folder_as_participant(self):
        """Recursive mode takes participant IDs from the first directory."""
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            root = Path(temporaryDirectory) / "raw"
            createEyePair(root / "300" / "session" / "000")
            createEyePair(root / "301" / "000")

            discovered = discoverEyeVideos(root, recursive=True)

            self.assertEqual(
                [(item.participantId, item.eyeId) for item in discovered],
                [("300", "eye0"), ("300", "eye1"), ("301", "eye0"), ("301", "eye1")],
            )

    def test_ignores_hidden_files_and_directories(self):
        """Hidden sidecars and hidden archives do not create duplicates."""
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            participant = Path(temporaryDirectory) / "300"
            createEyePair(participant)
            hidden = participant / ".archive"
            createEyePair(hidden)
            (participant / "._eye0.mp4").touch()

            discovered = discoverEyeVideos(participant)

            self.assertEqual(len(discovered), 2)

    def test_rejects_missing_eye(self):
        """A participant missing either required eye video is rejected."""
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            participant = Path(temporaryDirectory) / "300"
            participant.mkdir()
            (participant / "eye0.mp4").touch()

            with self.assertRaisesRegex(FileNotFoundError, "missing: eye1.mp4"):
                discoverEyeVideos(participant)

    def test_rejects_duplicate_eye_video(self):
        """Multiple videos for the same eye are rejected as ambiguous."""
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            participant = Path(temporaryDirectory) / "300"
            createEyePair(participant / "first")
            duplicate = participant / "second"
            duplicate.mkdir(parents=True)
            (duplicate / "eye0.mp4").touch()

            with self.assertRaisesRegex(ValueError, "multiple matching eye videos"):
                discoverEyeVideos(participant)


if __name__ == "__main__":
    unittest.main()
