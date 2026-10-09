"""Tests for release identification and dirty-tree provenance."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pylidsPipeline import provenance
from pylidsPipeline import __version__


class ProvenanceTests(unittest.TestCase):
    """Verify clean release recognition and development fingerprints."""

    def test_clean_version_tag_is_a_verified_release(self):
        """A clean matching tag and lockfile form verified provenance."""
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            root = Path(temporaryDirectory)
            (root / "uv.lock").write_text("locked")
            commit = "a" * 40
            responses = {
                ("rev-parse", "HEAD"): f"{commit}\n".encode(),
                ("status", "--porcelain=v1", "-z", "--untracked-files=all"): b"",
                ("tag", "--points-at", "HEAD"): f"v{__version__}\n".encode(),
            }

            with patch.object(
                provenance,
                "_git",
                side_effect=lambda unusedRoot, *args: responses.get(args),
            ):
                result = provenance.getExtractorProvenance(root)

            self.assertTrue(result["is_release"])
            self.assertEqual(result["release_id"], f"v{__version__}")
            self.assertEqual(result["git_commit"], commit)
            self.assertFalse(result["working_tree_dirty"])
            self.assertIsNotNone(result["uv_lock_sha256"])
            provenance.requireReleasedCheckout(result)

    def test_dirty_checkout_has_unique_fingerprint_and_is_rejected(self):
        """Dirty source gets a fingerprint and fails the release guard."""
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            root = Path(temporaryDirectory)
            (root / "uv.lock").write_text("locked")
            responses = {
                ("rev-parse", "HEAD"): ("b" * 40 + "\n").encode(),
                ("status", "--porcelain=v1", "-z", "--untracked-files=all"): b" M file.py\0",
                ("tag", "--points-at", "HEAD"): f"v{__version__}\n".encode(),
                ("diff", "--binary", "HEAD", "--"): b"changed source",
                ("ls-files", "--others", "--exclude-standard", "-z"): b"",
            }

            with patch.object(
                provenance,
                "_git",
                side_effect=lambda unusedRoot, *args: responses.get(args),
            ):
                result = provenance.getExtractorProvenance(root)

            self.assertFalse(result["is_release"])
            self.assertIn(".dirty.", result["release_id"])
            self.assertTrue(result["source_fingerprint"].startswith("sha256:"))
            with self.assertRaisesRegex(RuntimeError, "working tree is not clean"):
                provenance.requireReleasedCheckout(result)


if __name__ == "__main__":
    unittest.main()
