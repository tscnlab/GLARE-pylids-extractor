"""Derive complete pupil bundles from archived predictions without model inference."""

import json
from pathlib import Path
import sys
import tempfile

import numpy as np

from pylidsPipeline import __version__
from pylidsPipeline.bundle import (
    buildQc, publicationArrays, exportSchemaVersion, manifestFile, npzFile, qcFile,
    runtimeMetadata, sha256File, utcNow, validateNpzArchive, writeJsonAtomic,
)
from pylidsPipeline.provenance import getExtractorProvenance, requireReleasedCheckout
from pylidsPipeline.pupil import (
    defaultPupilKeypointCutoff, fitPupilFrame, pupilFitConfig,
    pupilFitSoftware, validatePupilCutoff,
)


def _separatePaths(source, destination):
    """Require disjoint roots so refitting cannot replace or rediscover its inputs."""
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("Input and output folders must be separate, non-overlapping paths")


def refitPupilBundle(inputFolder, outputFolder, pupilKeypointCutoff=defaultPupilKeypointCutoff,
                    extractorProvenance=None, progress=False):
    """Refit every row of one trusted pupil bundle into a new three-file bundle.

    Only ellipse, diameter and normalized centre are recomputed. All original
    arrays, including keypoints, confidence, IDs and any timestamps, retain
    their rows and values. Video dimensions and inference identities come from
    the input manifest. Originals are never overwritten; parent hashes and the
    complete parent manifest document the derivation.
    """
    cutoff = validatePupilCutoff(pupilKeypointCutoff)
    source, output = Path(inputFolder).resolve(), Path(outputFolder).resolve()
    _separatePaths(source, output)
    if output.exists():
        raise FileExistsError(f"Refit output must be new: {output}")
    parentPath, sourceNpz, sourceQc = (source/name for name in (manifestFile, npzFile, qcFile))
    parentHash = sha256File(parentPath)
    parent = json.loads(parentPath.read_text())
    if parent.get("feature") != "pupil":
        raise ValueError(f"Only pupil bundles can be refitted: {source}")
    sourceHash, qcHash = sha256File(sourceNpz), sha256File(sourceQc)
    if sourceHash != parent.get("npz_sha256") or qcHash != parent.get("qc_sha256"):
        raise ValueError(f"Source bundle hash mismatch: {source}")
    validateNpzArchive(sourceNpz)
    with np.load(sourceNpz, allow_pickle=True) as archive:
        data = {key: archive[key] for key in archive.files}
    x, y, confidence = (np.asarray(data[key]) for key in
                         ("dlc_kpts_x", "dlc_kpts_y", "dlc_confidence"))
    if x.ndim != 2 or x.shape[1] != 16 or y.shape != x.shape or confidence.shape != x.shape:
        raise ValueError("Refitting requires N x 16 pupil x/y/confidence arrays")
    frameCount = len(x)
    if not frameCount:
        raise ValueError("Input pupil export contains no frames")
    metadata = parent["analysis_video"]
    width, height = metadata.get("frame_width"), metadata.get("frame_height")
    if (width is None or height is None or not np.isfinite([width, height]).all()
            or width <= 0 or height <= 0):
        raise ValueError("Positive analysis-video dimensions are required for norm_pos")
    if metadata.get("frame_count") != frameCount:
        raise ValueError("Saved rows differ from the analysed video frame count")
    if buildQc(data, "pupil")["integrity_status"] != "pass":
        raise ValueError("Input pupil arrays failed integrity validation")

    ellipses = np.empty(frameCount, dtype=object)
    diameters = np.empty(frameCount, dtype=float)
    positions = np.empty((frameCount, 2), dtype=float)
    for frame in range(frameCount):
        ellipse, diameter = fitPupilFrame(x[frame], y[frame], confidence[frame], cutoff)
        ellipses[frame], diameters[frame] = ellipse, diameter
        positions[frame] = np.asarray(ellipse["center"]) / [width, height]
        if progress and frame % 10000 == 0:
            print(f"Refitting {source.name}: {frame}/{frameCount} rows", file=sys.stderr, flush=True)
    data.update(ellipse=ellipses, diameter=diameters, norm_pos=positions)
    for field in ("ellipse_center", "ellipse_axes", "ellipse_angle"):
        data.pop(field, None)
    data = publicationArrays(data, "pupil", parent["extraction_config"].get("test_start_frame", 0), parent.get("input_video_sha256"))
    qc = buildQc(data, "pupil")
    if qc["integrity_status"] != "pass":
        raise ValueError("Refitted pupil arrays failed integrity validation")
    provenance = extractorProvenance if extractorProvenance is not None else getExtractorProvenance()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pupil-refit-", dir=output.parent) as temporary:
        stage = Path(temporary)/"bundle"
        stage.mkdir()
        np.savez(stage/npzFile, **data)
        validateNpzArchive(stage/npzFile)
        writeJsonAtomic(qc, stage/qcFile)
        # Preserve model and input identities; new geometry/runtime provenance is
        # explicit, and the full original inference manifest remains in the parent.
        manifest = {
            **parent,
            "export_schema_version": exportSchemaVersion,
            "operation": "pupil_refit",
            "extractor_version": __version__,
            "extractor_release": provenance,
            "extraction_config": {**parent["extraction_config"],
                                  "extractor_release": provenance,
                                  "pupil_fit": pupilFitConfig(cutoff)},
            "pupil_fit_software": pupilFitSoftware(),
            "refit_code_sha256": sha256File(__file__),
            "pupil_fitter_sha256": sha256File(Path(__file__).with_name("pupil.py")),
            "runtime": runtimeMetadata(),
            "numpy_version": np.__version__,
            "parent_bundle": {"manifest_sha256": parentHash, "npz_sha256": sourceHash,
                              "qc_sha256": qcHash, "manifest": parent},
            "npz_file": npzFile,
            "npz_sha256": sha256File(stage/npzFile),
            "qc_file": qcFile,
            "qc_sha256": sha256File(stage/qcFile),
            "generated_at": utcNow(),
            "reused": False,
        }
        writeJsonAtomic(manifest, stage/manifestFile)
        if (sha256File(sourceNpz) != sourceHash or sha256File(parentPath) != parentHash
                or sha256File(sourceQc) != qcHash):
            raise RuntimeError("Input bundle changed during refitting; output was not published")
        if output.exists():
            raise FileExistsError(f"Refit output appeared during processing: {output}")
        stage.rename(output)
    return {"input": str(source), "output": str(output/npzFile),
            "frame_count": frameCount, "pupil_keypoint_cutoff": cutoff,
            "valid_fit_frame_count": qc["valid_fit_frame_count"]}


def refitPupilExports(inputFolder, outputFolder, pupilKeypointCutoff=defaultPupilKeypointCutoff,
                     progress=True, requireRelease=False):
    """Refit one pupil bundle or all pupil bundles below a cohort export root.

    The relative directory layout is preserved. Eyelid bundles are not read as
    data or copied. The output root must be new, and both roots must be disjoint.
    """
    cutoff = validatePupilCutoff(pupilKeypointCutoff)
    source, output = Path(inputFolder).resolve(), Path(outputFolder).resolve()
    _separatePaths(source, output)
    if not source.is_dir():
        raise FileNotFoundError(f"Input export folder not found: {source}")
    if output.exists():
        raise FileExistsError(f"Refit output root must be new: {output}")
    paths = ([source/manifestFile] if (source/manifestFile).is_file()
             else sorted(source.rglob(manifestFile)))
    bundles = [path.parent for path in paths if json.loads(path.read_text()).get("feature") == "pupil"]
    if not bundles:
        raise FileNotFoundError(f"No pupil bundles found below {source}")
    provenance = getExtractorProvenance()
    if requireRelease:
        requireReleasedCheckout(provenance)
    return [refitPupilBundle(bundle, output/bundle.relative_to(source), cutoff,
                            extractorProvenance=provenance, progress=progress)
            for bundle in bundles]
