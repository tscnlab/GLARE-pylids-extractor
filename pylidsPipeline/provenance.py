"""Identify the exact extractor source and lock file used for an export."""

import hashlib
import os
import subprocess
from pathlib import Path

from pylidsPipeline import __version__


projectRoot = Path(__file__).resolve().parents[1]


def _git(root, *arguments):
    """Run a read-only Git query and return stdout bytes on success."""
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), *arguments],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return completed.stdout if completed.returncode == 0 else None


def _fileSha256(path):
    """Return a file SHA-256 digest, or ``None`` when it cannot be read."""
    digest = hashlib.sha256()
    try:
        with Path(path).open("rb") as sourceFile:
            for chunk in iter(lambda: sourceFile.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def _dirtySourceFingerprint(root, commit, status):
    """Hash committed, modified, and untracked source state reproducibly."""
    digest = hashlib.sha256()
    digest.update(commit.encode("ascii"))
    digest.update(status)
    digest.update(_git(root, "diff", "--binary", "HEAD", "--") or b"")
    untracked = _git(root, "ls-files", "--others", "--exclude-standard", "-z")
    for relativeBytes in sorted(filter(None, (untracked or b"").split(b"\0"))):
        digest.update(relativeBytes)
        path = root / os.fsdecode(relativeBytes)
        if path.is_file():
            try:
                with path.open("rb") as sourceFile:
                    for chunk in iter(lambda: sourceFile.read(1024 * 1024), b""):
                        digest.update(chunk)
            except OSError:
                digest.update(b"<unreadable>")
    return f"sha256:{digest.hexdigest()}"


def getExtractorProvenance(root=None):
    """Return version, Git, dirty-tree, and lockfile provenance metadata."""
    root = Path(root or projectRoot).resolve()
    commitBytes = _git(root, "rev-parse", "HEAD")
    commit = commitBytes.decode("ascii").strip() if commitBytes else None
    status = _git(root, "status", "--porcelain=v1", "-z", "--untracked-files=all")
    dirty = bool(status) if status is not None else None
    tagsBytes = _git(root, "tag", "--points-at", "HEAD") if commit else None
    tags = sorted(
        line.strip()
        for line in (tagsBytes or b"").decode("utf-8", errors="replace").splitlines()
        if line.strip()
    )
    expectedTags = (f"v{__version__}", __version__)
    versionTag = next((tag for tag in expectedTags if tag in tags), None)
    lockHash = _fileSha256(root / "uv.lock")

    if commit and dirty is False:
        sourceFingerprint = f"git:{commit}"
    elif commit and dirty is True:
        sourceFingerprint = _dirtySourceFingerprint(root, commit, status)
    else:
        sourceFingerprint = None

    isRelease = bool(
        commit
        and dirty is False
        and versionTag is not None
        and lockHash is not None
    )
    if isRelease:
        releaseId = versionTag
    elif commit:
        releaseId = f"{__version__}+g{commit[:12]}"
        if dirty:
            releaseId += f".dirty.{sourceFingerprint.removeprefix('sha256:')[:12]}"
    elif lockHash:
        releaseId = f"{__version__}+archive.{lockHash[:12]}"
    else:
        releaseId = f"{__version__}+unknown"

    return {
        "version": __version__,
        "release_id": releaseId,
        "is_release": isRelease,
        "git_commit": commit,
        "git_tags": tags,
        "version_tag": versionTag,
        "working_tree_dirty": dirty,
        "source_fingerprint": sourceFingerprint,
        "uv_lock_sha256": lockHash,
    }


def requireReleasedCheckout(provenance):
    """Raise unless provenance describes a clean, locked, version-tagged tree."""
    problems = []
    if provenance.get("git_commit") is None:
        problems.append("the Git commit cannot be determined")
    if provenance.get("working_tree_dirty") is not False:
        problems.append("the Git working tree is not clean")
    if provenance.get("version_tag") is None:
        problems.append(
            f"HEAD is not tagged v{provenance.get('version', __version__)}"
        )
    if provenance.get("uv_lock_sha256") is None:
        problems.append("uv.lock is missing or unreadable")
    if problems:
        raise RuntimeError(
            "A verified extractor release is required: "
            + "; ".join(problems)
            + ". Commit the intended source, tag that commit with the package "
            "version, and run again from the clean checkout."
        )
