"""Configure and replay pupil geometry while retaining all neural predictions."""

from contextlib import contextmanager
from functools import wraps
import importlib
import importlib.metadata
import json
import math


defaultPupilKeypointCutoff = 0.3


def validatePupilCutoff(cutoff):
    """Return a finite confidence cutoff in [0, 1], or raise a clear input error."""
    try:
        cutoff = float(cutoff)
    except (TypeError, ValueError) as error:
        raise ValueError("Pupil keypoint cutoff must be a finite number in [0, 1]") from error
    if not math.isfinite(cutoff) or not 0 <= cutoff <= 1:
        raise ValueError("Pupil keypoint cutoff must be a finite number in [0, 1]")
    return cutoff


def pupilFitConfig(cutoff):
    """Return the effective pupil geometry policy recorded in export provenance."""
    return {
        "keypoint_confidence_cutoff": validatePupilCutoff(cutoff),
        "confidence_comparison": ">",
        "minimum_keypoints": 6,
        "method": "skimage.measure.EllipseModel",
        "use_ransac": False,
        "policy_version": "1.0.0",
    }


def pupilFitSoftware():
    """Describe fitting dependencies and SciPy wheel provenance without loading models."""
    result = {}
    for package in ("numpy", "scipy", "scikit-image"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = None
    try:
        scipy = importlib.metadata.distribution("scipy")
        result["scipy_wheel"] = scipy.read_text("WHEEL")
        result["scipy_install_source"] = json.loads(scipy.read_text("direct_url.json") or "null")
    except importlib.metadata.PackageNotFoundError:
        pass
    return result


@contextmanager
def configuredPupilFit(cutoff):
    """Scope the pinned Pylids fitter cutoff to a single serial model call.

    Pylids does not forward a cutoff from ``analyze_video``. Wrap its actual
    fitter so predictions and the original fit implementation remain unchanged.
    Restore the function even on error. Extraction workers are separate processes;
    concurrent model calls within one process are not supported.
    """
    cutoff = validatePupilCutoff(cutoff)
    implementation = importlib.import_module("pylids.pylids")
    original = implementation.fit_pupil

    @wraps(original)
    def configured(*args, **kwargs):
        """Apply the explicit cutoff to Pylids' existing default fitting path."""
        kwargs["p_cutoff"] = cutoff
        return original(*args, **kwargs)

    implementation.fit_pupil = configured
    try:
        yield
    finally:
        implementation.fit_pupil = original


def fitPupilFrame(x, y, confidence, cutoff):
    """Replay the pinned default pupil fitter and return an ellipse and diameter.

    Inputs are sixteen saved x/y coordinates and their unmodified confidence
    scores. Failure returns zero geometry, following Pylids. No models are loaded.
    This is the non-RANSAC path verified against the archived 0.4 benchmark.
    """
    import numpy as np
    from skimage.measure import EllipseModel

    empty = {"center": [0., 0.], "axes": [0., 0.], "angle": 0.}
    selected = np.asarray(confidence) > cutoff
    if selected.sum() < 6:
        return empty, 0.
    points = np.vstack((np.asarray(x)[selected], np.asarray(y)[selected])).T
    try:
        model = EllipseModel()
        model.estimate(points)
        # Pinned Pylids evaluates residuals even when RANSAC is disabled.
        model.residuals(points)
        xc, yc, a, b, theta = model.params
        return {"center": [float(xc), float(yc)], "axes": [float(2*a), float(2*b)],
                "angle": float(theta * (180 / np.pi))}, float(np.mean([2*a, 2*b]))
    except (ValueError, TypeError, ArithmeticError, np.linalg.LinAlgError):
        return empty, 0.
