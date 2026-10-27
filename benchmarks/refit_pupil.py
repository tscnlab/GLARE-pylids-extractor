"""Compare pupil confidence cutoffs offline on a verified review's exact frames.

Replay Pylids' default six-point, non-RANSAC EllipseModel fit, verify the 0.4
baseline against saved geometry, and reuse lossless raw pixels from the review
PNGs. This is a diagnostic experiment: it never rewrites extraction bundles.
"""

import argparse
import csv
import html
from importlib.metadata import distribution, version
import json
from pathlib import Path
import platform
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.measure import EllipseModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.inspect_pupil import renderFrame
from pylidsPipeline.bundle import sha256File, writeJsonAtomic


def refit(x, y, confidence, cutoff):
    """Return a Pylids-format ellipse and diameter using its default fitting path."""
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


def positiveFit(ellipse, diameter):
    """Return structural geometry validity without imposing a scientific quality mask."""
    return bool(np.isfinite([*ellipse["center"], *ellipse["axes"], ellipse["angle"], diameter]).all()
                and min(ellipse["axes"]) > 0 and diameter > 0)


def geometryVector(ellipse, diameter):
    """Flatten saved geometry for the baseline replay comparison."""
    return np.array([*ellipse["center"], *ellipse["axes"], ellipse["angle"], diameter])


def manualMetrics(ellipse, diameter, annotation):
    """Score approximate visible-boundary references; closed controls need no fit."""
    valid = positiveFit(ellipse, diameter)
    result = {"visibility": annotation.get("visibility", "unlabelled"),
              "reference_boundary_median_error_px": None,
              "reference_center_error_px": None, "reference_diameter_error_px": None}
    points = np.asarray(annotation.get("boundary_points", []), dtype=float)
    if not points.size:
        return result
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 5 or not np.isfinite(points).all():
        raise ValueError("Reference requires at least five finite (x, y) boundary points")
    if annotation.get("visibility") == "closed":
        raise ValueError("Closed-eye controls must not have pupil boundary points")
    if not valid:
        return result
    model = EllipseModel()
    model.params = (*ellipse["center"], *np.asarray(ellipse["axes"]) / 2,
                    np.deg2rad(ellipse["angle"]))
    result["reference_boundary_median_error_px"] = float(np.median(model.residuals(np.array(points))))
    if annotation.get("full_boundary", False):
        reference = EllipseModel()
        if not reference.estimate(np.array(points)):
            raise ValueError("Could not fit manually annotated full boundary")
        xc, yc, a, b, _ = reference.params
        result["reference_center_error_px"] = float(np.linalg.norm(np.array(ellipse["center"]) - [xc, yc]))
        result["reference_diameter_error_px"] = float(abs(diameter - (a+b)))
    return result


def comparisonImage(raw, frame, category, data, fits, cutoffs, annotation):
    """Draw raw pixels beside three cutoff panels, preserving identical image scale."""
    width, height = raw.size
    result = Image.new("RGB", ((len(cutoffs)+1)*width, height+68), "#171b22")
    result.paste(raw, (0, 68))
    drawing = ImageDraw.Draw(result)
    font = ImageFont.load_default(size=13)
    drawing.text((7, 5), f"Frame {frame} | RAW", fill="white", font=font)
    drawing.text((7, 24), category, fill="white", font=font)
    drawing.text((7, 43), annotation.get("visibility", "unlabelled"), fill="#cbd5e1", font=font)
    rawBgr = cv2.cvtColor(np.asarray(raw), cv2.COLOR_RGB2BGR)
    for column, (cutoff, (ellipse, diameter)) in enumerate(zip(cutoffs, fits), 1):
        candidate = {**data, "ellipse": [ellipse], "diameter": [diameter]}
        counts = (data["dlc_confidence"] > cutoff).sum(axis=1)
        valid = positiveFit(ellipse, diameter)
        pair = renderFrame(rawBgr, 0, candidate, counts, [valid], cutoff)
        panel = pair.crop((width, 68, width*2, height+68))
        referenceDrawing = ImageDraw.Draw(panel)
        for px, py in annotation.get("boundary_points", []):
            referenceDrawing.ellipse((px-1, py-1, px+1, py+1), fill="#00e5ff")
        result.paste(panel, (column*width, 68))
        x = column*width+7
        drawing.text((x, 5), f"Cutoff {cutoff:g} | {'fit' if valid else 'no fit'}", fill="white", font=font)
        drawing.text((x, 24), f"{counts[0]}/16 points | diameter {diameter:.2f}px", fill="white", font=font)
        drawing.text((x, 43), "green/pink points; yellow fit; cyan reference", fill="#cbd5e1", font=font)
    return result


def run(args):
    """Audit inputs, replay the fixed sample and write comparison images and metrics."""
    reportPath = args.review / "review.json"
    review = json.loads(reportPath.read_text())
    manifest = json.loads((args.bundle / "manifest.json").read_text())
    npz = args.bundle / "dlc_annotation.npz"
    if sha256File(npz) != review["npz_sha256"] or manifest != review["extraction_manifest"]:
        raise ValueError("Bundle does not match the verified visual review")
    annotations = json.loads(args.annotations.read_text()) if args.annotations else {}
    if annotations and annotations["source_sha256"] != review["source_sha256"]:
        raise ValueError("Manual references describe a different source video")
    if annotations.get("review_json_sha256", sha256File(reportPath)) != sha256File(reportPath):
        raise ValueError("Manual references describe a different visual review")
    labels = {a["frame"]: a for a in annotations.get("frames", [])}
    if len(labels) != len(annotations.get("frames", [])):
        raise ValueError("Manual references contain duplicate frame indices")
    if not set(labels) <= {s["frame"] for s in review["samples"]}:
        raise ValueError("Manual references include frames outside the fixed sample")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        raise ValueError("Output must be a new or empty directory")
    with np.load(npz, allow_pickle=True) as archive:
        data = {key: archive[key] for key in
                ("dlc_kpts_x", "dlc_kpts_y", "dlc_confidence", "ellipse", "diameter")}
    rows, images, maximumDifference = [], [], 0.
    args.output.mkdir(parents=True, exist_ok=True)
    for sample in review["samples"]:
        frame = sample["frame"]
        filename = f"frame-{frame:06d}.png"
        if sha256File(args.review / filename) != review["artifacts_sha256"][filename]:
            raise ValueError(f"Review frame hash mismatch: {filename}")
        small = {key: data[key][frame:frame+1] for key in
                 ("dlc_kpts_x", "dlc_kpts_y", "dlc_confidence")}
        fits = [refit(small["dlc_kpts_x"][0], small["dlc_kpts_y"][0],
                      small["dlc_confidence"][0], cutoff) for cutoff in args.cutoffs]
        baseline = geometryVector(*fits[args.cutoffs.index(.4)])
        saved = geometryVector(data["ellipse"][frame], data["diameter"][frame])
        maximumDifference = max(maximumDifference, float(np.max(np.abs(baseline-saved))))
        if not np.allclose(baseline, saved, rtol=1e-6, atol=1e-4):
            raise ValueError(f"Baseline 0.4 failed to reproduce saved frame {frame}")
        annotation = labels.get(frame, {})
        with Image.open(args.review / filename) as original:
            width = original.width // 2
            # inspect_pupil's raw half is lossless and has a fixed 68-pixel header.
            raw = original.crop((0, 68, width, original.height)).convert("RGB")
        comparison = comparisonImage(raw, frame, sample["category"], small, fits, args.cutoffs, annotation)
        comparison.save(args.output / filename)
        images.append(filename)
        for cutoff, (ellipse, diameter) in zip(args.cutoffs, fits):
            rows.append({"frame": frame, "category": sample["category"], "cutoff": cutoff,
                         "points_above_cutoff": int((small["dlc_confidence"] > cutoff).sum()),
                         "positive_fit": positiveFit(ellipse, diameter), "diameter_px": diameter,
                         "center_x": ellipse["center"][0], "center_y": ellipse["center"][1],
                         "axis_0_px": ellipse["axes"][0], "axis_1_px": ellipse["axes"][1],
                         **manualMetrics(ellipse, diameter, annotation)})
    with (args.output / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summaries = []
    sharedReferences = {r["frame"] for r in rows
                        if r["reference_boundary_median_error_px"] is not None}
    for cutoff in args.cutoffs:
        sharedReferences &= {r["frame"] for r in rows if r["cutoff"] == cutoff and r["positive_fit"]}
    for cutoff in args.cutoffs:
        selected = [r for r in rows if r["cutoff"] == cutoff]
        closed = [r for r in selected if r["visibility"] == "closed"]
        errors = [r["reference_boundary_median_error_px"] for r in selected
                  if r["reference_boundary_median_error_px"] is not None]
        sharedErrors = [r["reference_boundary_median_error_px"] for r in selected
                        if r["frame"] in sharedReferences]
        summaries.append({"cutoff": cutoff, "sample_frames": len(selected),
                          "positive_fits": sum(r["positive_fit"] for r in selected),
                          "maximum_sample_diameter_px": max((r["diameter_px"] for r in selected if r["positive_fit"]), default=None),
                          "closed_controls": len(closed), "closed_controls_with_fit": sum(r["positive_fit"] for r in closed),
                          "reference_frames_with_fit": len(errors),
                          "median_reference_boundary_error_px": float(np.median(errors)) if errors else None,
                          "shared_reference_frames": len(sharedErrors),
                          "median_shared_reference_boundary_error_px": float(np.median(sharedErrors)) if sharedErrors else None,
                          "whole_recording_eligible_frames": int(((data["dlc_confidence"] > cutoff).sum(axis=1) >= 6).sum())})
    pages = []
    for page, start in enumerate(range(0, len(images), 6), 1):
        with Image.open(args.output / images[start]) as first:
            sheet = Image.new("RGB", (first.width, first.height*min(6, len(images)-start)), "#171b22")
            height = first.height
        for row, name in enumerate(images[start:start+6]):
            with Image.open(args.output / name) as im:
                sheet.paste(im, (0, row*height))
        name = f"comparison-sheet-{page:02d}.png"
        sheet.save(args.output / name)
        pages.append(name)
    body = ['<h1>Pupil cutoff comparison</h1>',
            '<p>Same 60 frames and saved keypoints; raw | 0.4 | 0.3 | 0.2. '
            'Green: included points; pink: excluded; yellow: fitted ellipse. '
            'This stratified sample does not estimate recording-wide accuracy.</p>',
            '<p>The cutoff applies to individual DLC keypoints entering the ellipse fit. '
            'Six points are still required. Exported confidence scores are unchanged.</p>',
            '<p>Approximate visual reference points are exploratory annotations, not independent ground truth. '
            'Whole-recording eligibility counts are not refitted coverage or accuracy.</p>']
    referenceCount = sum(bool(a.get("boundary_points")) for a in labels.values())
    body.append('<table border="1" cellpadding="8"><tr><th>Cutoff</th><th>Sample fits</th>'
                '<th>Visible references fitted</th><th>Closed controls fitted</th>'
                '<th>Largest sample diameter</th></tr>')
    for s in summaries:
        maximum = s["maximum_sample_diameter_px"]
        maximumText = f"{maximum:.2f} px" if maximum is not None else "no fits"
        body.append(f'<tr><td>{s["cutoff"]}</td><td>{s["positive_fits"]}/{s["sample_frames"]}</td>'
                    f'<td>{s["reference_frames_with_fit"]}/{referenceCount}</td>'
                    f'<td>{s["closed_controls_with_fit"]}/{s["closed_controls"]}</td>'
                    f'<td>{maximumText}</td></tr>')
    body.append('</table><details><summary>Exploratory numerical summaries</summary><pre>'
                +html.escape(json.dumps(summaries, indent=2))+'</pre></details>')
    body += ['<p><a href="comparison.csv">Per-frame measurements (CSV)</a> | '
             '<a href="comparison.json">Provenance and annotations (JSON)</a></p>',
             '<h2>Approximate visible-boundary references</h2>']
    for annotation in annotations.get("frames", []):
        if annotation.get("boundary_points"):
            name = f'frame-{annotation["frame"]:06d}.png'
            body.append(f'<p><a href="{name}"><img src="{name}" style="width:100%"></a></p>')
    body.append('<details><summary>Closed-eye controls</summary>')
    for annotation in annotations.get("frames", []):
        if annotation.get("visibility") == "closed":
            name = f'frame-{annotation["frame"]:06d}.png'
            body.append(f'<p><a href="{name}"><img src="{name}" style="width:100%"></a></p>')
    body.append('</details><details><summary>All sampled frames: comparison sheets</summary>')
    body += [f'<p><a href="{name}"><img src="{name}" style="width:100%"></a></p>' for name in pages]
    body.append('</details>')
    (args.output / "index.html").write_text('<!doctype html><html><meta charset="utf-8">'
        '<title>Pupil cutoff comparison</title><body style="background:#171b22;color:white;'
        'font:16px sans-serif;max-width:1600px;margin:auto">'+"\n".join(body)+'</body></html>')
    result = {"cutoffs": args.cutoffs, "minimum_points": 6, "use_ransac": False,
              "baseline_max_absolute_geometry_difference": maximumDifference,
              "baseline_rtol": 1e-6, "baseline_atol": 1e-4,
              "summary": summaries, "review_json_sha256": sha256File(reportPath),
              "source_sha256": review["source_sha256"], "npz_sha256": review["npz_sha256"],
              "script_sha256": sha256File(__file__), "manual_annotations": annotations,
              "manual_annotations_sha256": sha256File(args.annotations) if args.annotations else None,
              "runtime": {"python": platform.python_version(), "platform": platform.platform()},
              "scipy_wheel_metadata": distribution("scipy").read_text("WHEEL"),
              "scipy_install_source": json.loads(distribution("scipy").read_text("direct_url.json") or "null"),
              "versions": {name: version(name) for name in ("numpy", "scipy", "scikit-image", "pillow", "opencv-python")},
              "artifacts_sha256": {p.name: sha256File(p) for p in sorted(args.output.iterdir())}}
    writeJsonAtomic(result, args.output / "comparison.json")
    print(json.dumps(summaries, indent=2))
    print(f"Maximum 0.4 baseline geometry difference: {maximumDifference:g}")
    return result


def main():
    """Parse explicit inputs and replay three cutoffs without importing neural models."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--cutoffs", nargs=3, type=float, default=[.4, .3, .2])
    args = parser.parse_args()
    if args.cutoffs != [.4, .3, .2]:
        parser.error("This controlled experiment requires --cutoffs 0.4 0.3 0.2")
    run(args)


if __name__ == "__main__":
    main()
