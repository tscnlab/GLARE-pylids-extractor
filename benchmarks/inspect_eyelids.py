"""Review saved eyelid landmarks/curves on time-aligned bright-light video frames.

This diagnostic performs no inference, threshold tuning or refitting. It requires
full-length, hashed exports and decodes the original video sequentially. Eye0 is
rotated into the analysis orientation for display, as its manifest specifies.
"""

import argparse
import csv
from datetime import datetime
import html
import json
from pathlib import Path
import re
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pylidsPipeline.bundle import sha256File, validateNpzArchive, writeJsonAtomic
from pylidsPipeline.provenance import getExtractorProvenance


def unixTime(value):
    """Parse an explicit-offset ISO timestamp, including the timing CSV's +0100 form."""
    value = re.sub(r"([+-]\d{2})(\d{2})$", r"\1:\2", value)
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError("Trial timestamps require an explicit UTC offset")
    return parsed.timestamp()


def calibrationLevels(path):
    """Return condition-indexed photopic lux and melanopic EDI from the source calibration."""
    rows = list(csv.reader(Path(path).open(encoding="utf-8-sig"), delimiter=";"))
    def values(label):
        """Read one uniquely labelled six-condition calibration row."""
        found = [row for row in rows if row and row[0] == label]
        if len(found) != 1:
            raise ValueError(f"Expected one calibration row: {label}")
        result = [float(value.replace(",", ".")) for value in found[0][1:]]
        if len(result) != 6 or not np.isfinite(result).all():
            raise ValueError("Calibration must contain six finite condition values")
        return result
    lux = values("Illuminance [lx] (CIE1931 2°)")
    medi = values("X v,mel,D65 (MEDI) [lx]")
    return {condition: {"photopic_lux": lux[condition], "melanopic_edi_lux": medi[condition]}
            for condition in range(6)}


def selectTrials(events, participant, levels):
    """Choose first/middle/last maximum-light trials and the first lowest-light control."""
    selected = [dict(row, trial=int(row["trial"]), condition=int(row["condition"]))
                for row in events if row["participant_id"] == str(participant)]
    selected.sort(key=lambda row: row["trial"])
    if not selected:
        raise ValueError("No trial events for this participant")
    brightest = max(levels, key=lambda condition: levels[condition]["photopic_lux"])
    darkest = min(levels, key=lambda condition: levels[condition]["photopic_lux"])
    bright = [row for row in selected if row["condition"] == brightest]
    dark = [row for row in selected if row["condition"] == darkest]
    if not bright or not dark:
        raise ValueError("Brightest and darkest conditions are both required")
    indices = sorted(set([0, len(bright)//2, len(bright)-1]))
    return [dict(bright[index], selection="bright") for index in indices] + [dict(dark[0], selection="control")]


def nearestFrame(timestamps, target):
    """Find the nearest recorded sample, with earlier-frame tie breaking and no FPS inference."""
    right = int(np.searchsorted(timestamps, target))
    choices = [index for index in (right-1, right) if 0 <= index < len(timestamps)]
    if not choices or target < timestamps[0] or target > timestamps[-1]:
        raise ValueError("Requested trial time lies outside the eye recording")
    return min(choices, key=lambda index: (abs(timestamps[index]-target), index))


def apertureDiagnostics(data, cutoff=0.2, minimumPairs=3):
    """Return a confidence-supported landmark gap, pair counts and interframe point motion.

    These quantities select diagnostic examples; they are not ground-truth
    closure labels. The gap uses the same 15 upper/lower pairs as the analysis.
    """
    x, y, confidence = (data[key] for key in ("dlc_kpts_x", "dlc_kpts_y", "dlc_confidence"))
    gap = y[:, 17:32]-y[:, 2:17]
    good = (np.isfinite(gap) & (gap >= 0) & (confidence[:, 17:32] > cutoff)
            & (confidence[:, 2:17] > cutoff))
    count = good.sum(axis=1)
    aperture = np.full(len(y), np.nan)
    for frame in np.flatnonzero(count >= minimumPairs):
        aperture[frame] = np.median(gap[frame, good[frame]])
    motion = np.full(len(y), np.nan)
    difference = np.hypot(np.diff(x, axis=0), np.diff(y, axis=0))
    supported = (confidence[1:] > cutoff) & (confidence[:-1] > cutoff) & np.isfinite(difference)
    for row in np.flatnonzero(supported.sum(axis=1) >= minimumPairs):
        motion[row+1] = np.median(difference[row, supported[row]])
    return aperture, count, motion


def selectSamples(timestamps, trials, aperture, motion, sampleTimes, plateau, contextOffsets):
    """Select fixed-time frames and targeted narrow-gap/motion cases in bright plateaus.

    Context frames use real elapsed seconds. Deliberate extrema are labelled;
    neither their frequency nor their accuracy estimates population prevalence.
    """
    records = []
    for trial in trials:
        onset = unixTime(trial["lights_on_pupil_ts"])
        def add(target, role, group):
            """Append a requested time with its exact selected frame and timing error."""
            frame = nearestFrame(timestamps, target)
            records.append({"trial": trial["trial"], "condition": trial["condition"],
                            "selection": trial["selection"], "frame": frame, "role": role,
                            "group": group, "relative_seconds": float(timestamps[frame]-onset),
                            "requested_relative_seconds": float(target-onset),
                            "time_error_seconds": float(timestamps[frame]-target)})
        for relative in sampleTimes:
            add(onset+relative, "fixed_time", f"trial-{trial['trial']}-fixed")
        if trial["selection"] != "bright":
            continue
        within = np.flatnonzero((timestamps >= onset+plateau[0]) & (timestamps <= onset+plateau[1]))
        eligible = within[np.isfinite(aperture[within])]
        if len(eligible):
            narrowest = int(eligible[np.argmin(aperture[eligible])])
            for offset in contextOffsets:
                add(timestamps[narrowest]+offset, "narrow_gap_context", f"trial-{trial['trial']}-narrow")
        eligible = within[np.isfinite(motion[within])]
        # Exclude acquisition gaps, which are not observed rapid eyelid movement.
        eligible = eligible[(timestamps[eligible]-timestamps[np.maximum(eligible-1, 0)]) <= 0.1]
        if len(eligible):
            frame = int(eligible[np.argmax(motion[eligible])])
            add(timestamps[frame], "largest_landmark_step", f"trial-{trial['trial']}-motion")
    return records


def curveSupportDiagnostics(data, frame, cutoff=0.2):
    """Separate polynomial crossing inside confident-point support from extrapolation.

    Include both corners in each lid exactly as pinned Pylids does. These are
    geometric checks, not anatomical accuracy measurements or rejection rules.
    """
    x, confidence = data["dlc_kpts_x"][frame], data["dlc_confidence"][frame]
    upper = np.r_[0:17]
    lower = np.r_[0:2, 17:32]
    supports = [x[indices][confidence[indices] > cutoff] for indices in (upper, lower)]
    grid, up, low = (data[key][frame] for key in ("eyelid_x", "eyelid_up_y", "eyelid_lo_y"))
    if min(map(len, supports)) < 5 or not np.isfinite([grid, up, low]).all():
        return {"supported_curve_samples": 0, "crossed_curve_samples": None,
                "shared_fit_x_start": None, "shared_fit_x_end": None}
    start, end = max(values.min() for values in supports), min(values.max() for values in supports)
    inside = (grid >= start) & (grid <= end)
    return {"supported_curve_samples": int(inside.sum()),
            "crossed_curve_samples": int((up[inside] > low[inside]).sum()),
            "shared_fit_x_start": float(start), "shared_fit_x_end": float(end)}


def renderFrame(frame, index, data, record, cutoff):
    """Draw independent raw/landmark/curve panels without hiding low-confidence points."""
    height, width = frame.shape[:2]
    landmarks, curves = frame.copy(), frame.copy()
    x, y, confidence = (data[key][index] for key in ("dlc_kpts_x", "dlc_kpts_y", "dlc_confidence"))
    for point, (px, py, value) in enumerate(zip(x, y, confidence)):
        if not np.isfinite([px, py, value]).all():
            continue
        colour = (0, 220, 255) if point < 2 else ((255, 220, 0) if point < 17 else (30, 130, 255))
        cv2.circle(landmarks, (int(round(px)), int(round(py))), 2, colour,
                   -1 if value > cutoff else 1, cv2.LINE_AA)
    for key, colour in (("eyelid_up_y", (255, 220, 0)), ("eyelid_lo_y", (30, 130, 255))):
        points = np.column_stack((data["eyelid_x"][index], data[key][index]))
        if np.isfinite(points).all():
            cv2.polylines(curves, [np.clip(points, -10000, 10000).astype(np.int32)], False, colour, 1, cv2.LINE_AA)
    result = Image.new("RGB", (width*3, height+64), "#18212a")
    draw = ImageDraw.Draw(result)
    font = ImageFont.load_default(size=13)
    draw.text((8, 4), f"{record['eye']} | trial {record['trial']} condition {record['condition']} | "
              f"frame {index} | onset {record['relative_seconds']:+.3f}s | {record['role']}", font=font, fill="white")
    draw.text((8, 24), f"Mean landmark confidence {np.mean(confidence):.3f} | "
              f"pairs >{cutoff:g}: {record['supported_pairs']}/15 | "
              f"median gap {record['aperture_px'] if record['aperture_px'] is not None else 'NA'} px", font=font, fill="#d9e2ec")
    for panel, (image, title) in enumerate(((frame, "RAW"), (landmarks, "LANDMARKS"), (curves, "SAVED FITTED CURVES"))):
        draw.text((panel*width+8, 44), title, font=font, fill="white")
        result.paste(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)), (panel*width, 64))
    return result


def decodeSamples(video, output, data, records, rotate180, cutoff):
    """Sequentially decode exact source rows once; save lossless raw and overlay PNGs."""
    lookup = {}
    for record in records:
        lookup.setdefault(record["frame"], record)
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened() or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != len(data["dlc_kpts_x"]):
            raise ValueError("Source video and full saved arrays must have identical frame coverage")
        for index in range(max(lookup)+1):
            if not capture.grab():
                raise ValueError(f"Sequential decoding ended before frame {index}")
            if index in lookup:
                ok, frame = capture.retrieve()
                if not ok:
                    raise ValueError(f"Could not decode frame {index}")
                if rotate180:
                    frame = cv2.rotate(frame, cv2.ROTATE_180)
                stem = f"{lookup[index]['eye']}-{index:06d}"
                Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).save(output/f"raw-{stem}.png")
                renderFrame(frame, index, data, lookup[index], cutoff).save(output/f"{stem}.png")
            if index % 50000 == 0:
                print(f"{video.name}: decoded {index}/{max(lookup)}", flush=True)
    finally:
        capture.release()


def writeReport(output, review, annotations=None):
    """Write contact sheets and a self-contained local HTML report with human review notes."""
    notes = annotations or {"summary": [], "cases": []}
    summary = "".join(f"<li>{html.escape(text)}</li>" for text in notes.get("summary", []))
    sections = []
    for eye in sorted(review["eyes"], reverse=True):
        records = [record for record in review["samples"] if record["eye"] == eye]
        groups = list(dict.fromkeys(record["group"] for record in records))
        body = []
        for group in groups:
            selected = [record for record in records if record["group"] == group]
            images = [Image.open(output/f"{eye}-{record['frame']:06d}.png") for record in selected]
            sheet = Image.new("RGB", (images[0].width, sum(image.height for image in images)), "#18212a")
            top = 0
            for image in images:
                sheet.paste(image, (0, top)); top += image.height; image.close()
            filename = f"{eye}-{group}.png"
            sheet.save(output/filename)
            body.append(f'<h3>{html.escape(group)}</h3><a href="{filename}"><img src="{filename}" loading="lazy"></a>')
            relevant = [note for note in notes.get("cases", []) if note["eye"] == eye
                        and any(note["frame"] == record["frame"] for record in selected)]
            body.extend(f"<p><b>Frame {note['frame']}:</b> {html.escape(note['note'])}</p>" for note in relevant)
        title = f"{eye}: {'primary review' if eye == 'eye1' else 'camera-movement comparison'}"
        sections.append(f"<details {'open' if eye == 'eye1' else ''}><summary>{title}</summary>{''.join(body)}</details>")
    levels = review["calibration"].get(str(review["bright_condition"]),
                                       review["calibration"].get(review["bright_condition"]))
    tableRows = "".join(
        f"<tr><td>{row['eye']}</td><td>{row['trial']}</td><td>{row['condition']}</td>"
        f"<td>{100*row['finite_curve_fraction']:.1f}%</td>"
        f"<td>{100*row['supported_aperture_fraction']:.1f}%</td>"
        f"<td>{row['mean_landmark_confidence']:.3f}</td></tr>"
        for row in review.get("windows", []))
    trialText = ", ".join(f"{trial['trial']} (condition {trial['condition']})" for trial in review["trials"])
    (output/"index.html").write_text(f'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Bright-light eyelid tracking review</title>
<style>body{{background:#111923;color:#e5edf5;font:16px/1.5 system-ui;max-width:1080px;margin:32px auto;padding:0 16px}}
img{{width:100%;height:auto}}a{{color:#89ceff}}summary{{cursor:pointer;font-weight:700;padding:14px;background:#22303e}}
li{{margin:8px 0}}code{{background:#22303e;padding:2px 5px}}h3{{margin-top:30px}}
table{{border-collapse:collapse;width:100%}}th,td{{text-align:left;padding:8px;border-bottom:1px solid #394957}}</style>
<h1>Do Pylids landmarks follow the eyelids in bright light?</h1>
<p>Participant {html.escape(review['participant'])}; trials {trialText}. Maximum calibrated condition:
{levels['photopic_lux']:,.0f} photopic lux / {levels['melanopic_edi_lux']:,.0f} melanopic EDI lux.</p>
<p>Separate panels show <b>raw pixels</b>, <b>all 32 predicted landmarks</b>, and <b>saved polynomial curves</b>.
Cyan: upper lid. Orange: lower lid. Yellow: corners. Filled points exceed confidence 0.2;
hollow points do not. No blink threshold, model correction or refitting is applied.</p>
<h2>Review findings</h2><ul>{summary or '<li>Pending visual review.</li>'}</ul>
<h2>All samples in the selected 3–33 second plateaus</h2>
<p>Finite curves indicate that fitting returned numbers; they do not establish anatomical accuracy.
Supported aperture requires at least three of 15 nonnegative paired gaps with both confidences above 0.2.
The mean score is not a calibrated probability of correct tracking.</p>
<table><tr><th>Eye</th><th>Trial</th><th>Condition</th><th>Finite curves</th><th>Supported aperture</th><th>Mean confidence</th></tr>{tableRows}</table>
<h2>How to read this</h2><ul>
<li>If points miss the anatomical lid margin, changing the downstream blink threshold cannot repair those coordinates.</li>
<li>If points follow the margin but fitted curves depart from it, the polynomial fitting stage is a separate suspect.</li>
<li>If both track visible closure correctly, evaluate event definitions, confidence masks and blink thresholds downstream.</li>
</ul><p><b>For the current exploratory eye-event analysis:</b> the Pylids aperture is calculated from paired
raw landmark gaps, not these saved polynomial curves. Repairing curves alone would therefore not change
its detected events. Landmark placement, confidence support and interruption of observation are the relevant
upstream checks. Polynomial excursions beyond confident-point support must also be distinguished from
crossing inside that support; the frame table records the latter separately.</p><h2>Sampling and limits</h2>
<p>Fixed samples bracket exposures; targeted sequences surround the smallest supported landmark gap during
the programmed plateau (3–33 seconds), plus its largest landmark step. These are diagnostic selections,
not a random accuracy sample. The gap is a prediction-based proxy, not a manual closure label.</p>
<p>Times use <code>eye*_timestamps.npy</code> plus the recording's synchronized-to-system clock offset,
joined to explicit-offset pupil lights-on markers. Markers are not independent optical onset ground truth.
Every video is decoded sequentially; no fixed-FPS conversion or random seeking is used.
Eye0 raw pixels are rotated 180° into the analysis orientation. Its original inference used a re-encoded
rotated video; the display uses rotated original pixels. Eye1 was analysed without re-encoding.
The user reported moving the eye0 camera mid-recording; assess it separately.</p>
<p>The existing full participant-300 pilot provides the saved eyelid predictions. It predates the pupil-cutoff
change, which does not change eyelid predictions. One participant and a small purposive sample cannot establish
cohort accuracy, sensitivity or specificity. Images are private participant data.</p>
<p><a href="samples.csv">Sample frame table</a> · <a href="review.json">Parameters, provenance and hashes</a></p>
{''.join(sections)}</html>''', encoding="utf-8")


def main(arguments=None):
    """Validate inputs and generate a deterministic, provenance-linked eyelid review."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--bundles", type=Path, required=True, help="Participant root containing eye*/eyelid bundles")
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--participant", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eyes", nargs="+", choices=["eye0", "eye1"], default=["eye1"])
    parser.add_argument("--sample-times", nargs="+", type=float, default=[-1, 1, 18, 31])
    parser.add_argument("--context-offsets", nargs="+", type=float, default=[-.15, -.075, 0, .075, .15])
    parser.add_argument("--annotations", type=Path)
    args = parser.parse_args(arguments)
    if (not np.isfinite(args.sample_times).all() or not np.isfinite(args.context_offsets).all()
            or len(set(args.eyes)) != len(args.eyes)):
        parser.error("Sample/context times must be finite and eyes must be distinct")
    if args.output.exists():
        raise FileExistsError("Use a new output directory")
    args.output.mkdir(parents=True)
    levels = calibrationLevels(args.calibration)
    trials = selectTrials(list(csv.DictReader(args.events.open())), args.participant, levels)
    info = json.loads((args.recording/"info.player.json").read_text())
    offset = float(info["start_time_system_s"])-float(info["start_time_synced_s"])
    review = {"participant": args.participant, "parameters": {key: str(value) if isinstance(value, Path) else value
               for key, value in vars(args).items()}, "calibration": levels, "trials": trials,
              "bright_condition": next(trial["condition"] for trial in trials if trial["selection"] == "bright"),
              "clock_offset_seconds": offset, "plateau_seconds": [3, 33], "landmark_cutoff": .2,
              "minimum_pairs": 3, "eyes": {}, "samples": [], "windows": [], "input_hashes": {},
              "source": getExtractorProvenance(), "script_sha256": sha256File(__file__),
              "versions": {"numpy": np.__version__, "opencv": cv2.__version__}}
    for path in [args.events, args.calibration, args.recording/"info.player.json"]:
        review["input_hashes"][str(path)] = sha256File(path)
    for eye in args.eyes:
        folder = args.bundles/eye/"eyelid"
        manifest = json.loads((folder/"manifest.json").read_text())
        config = manifest["extraction_config"]
        if (manifest["feature"] != "eyelid" or manifest["eye_id"] != eye
                or config["test_start_frame"] != 0 or config["test_duration_frames"] is not None):
            raise ValueError("A full-length matching eyelid bundle is required")
        video = args.recording/f"{eye}.mp4"
        for path, expected in [(video, manifest["input_video_sha256"]),
                               (folder/"dlc_annotation.npz", manifest["npz_sha256"]),
                               (folder/"qc.json", manifest["qc_sha256"])]:
            digest = sha256File(path)
            if digest != expected:
                raise ValueError(f"Hash mismatch: {path}")
            review["input_hashes"][str(path)] = digest
        validateNpzArchive(folder/"dlc_annotation.npz")
        timestampPath = args.recording/f"{eye}_timestamps.npy"
        timestamps = np.load(timestampPath, allow_pickle=False).astype(float)+offset
        if not np.isfinite(timestamps).all() or not np.all(np.diff(timestamps) > 0):
            raise ValueError("Eye timestamps must be finite and strictly increasing")
        review["input_hashes"][str(timestampPath)] = sha256File(timestampPath)
        with np.load(folder/"dlc_annotation.npz", allow_pickle=False) as archive:
            data = {key: archive[key] for key in
                    ("dlc_kpts_x", "dlc_kpts_y", "dlc_confidence", "eyelid_x", "eyelid_up_y", "eyelid_lo_y")}
        if (any(len(value) != len(timestamps) for value in data.values())
                or data["dlc_kpts_x"].shape != (len(timestamps), 32)
                or data["dlc_kpts_y"].shape != data["dlc_kpts_x"].shape
                or data["dlc_confidence"].shape != data["dlc_kpts_x"].shape):
            raise ValueError("Full timestamp/video/landmark rows must align one-to-one")
        aperture, pairs, motion = apertureDiagnostics(data)
        finiteCurves = np.logical_and.reduce([
            np.isfinite(data[key]).all(axis=1) for key in ("eyelid_x", "eyelid_up_y", "eyelid_lo_y")])
        for trial in trials:
            onset = unixTime(trial["lights_on_pupil_ts"])
            within = (timestamps >= onset+3) & (timestamps <= onset+33)
            if not within.any():
                raise ValueError("Trial plateau is outside the recording")
            review["windows"].append({
                "eye": eye, "trial": trial["trial"], "condition": trial["condition"],
                "frame_count": int(within.sum()),
                "finite_curve_fraction": float(finiteCurves[within].mean()),
                "supported_aperture_fraction": float(np.isfinite(aperture[within]).mean()),
                "mean_landmark_confidence": float(np.mean(data["dlc_confidence"][within])),
            })
        records = selectSamples(timestamps, trials, aperture, motion, args.sample_times, [3, 33], args.context_offsets)
        for record in records:
            index = record["frame"]
            record.update(eye=eye, supported_pairs=int(pairs[index]),
                          aperture_px=round(float(aperture[index]), 3) if np.isfinite(aperture[index]) else None,
                          mean_confidence=float(np.mean(data["dlc_confidence"][index])))
            record.update(curveSupportDiagnostics(data, index))
        decodeSamples(video, args.output, data, records, config["rotate_180"], .2)
        review["samples"].extend(records)
        review["eyes"][eye] = {"manifest": manifest, "manifest_sha256": sha256File(folder/"manifest.json"),
                               "frame_count": len(timestamps), "rotation_for_display": config["rotate_180"]}
        del data
    notes = json.loads(args.annotations.read_text()) if args.annotations else None
    if args.annotations:
        review["input_hashes"][str(args.annotations)] = sha256File(args.annotations)
    writeReport(args.output, review, notes)
    with (args.output/"samples.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(review["samples"][0]))
        writer.writeheader(); writer.writerows(review["samples"])
    review["artifacts_sha256"] = {path.name: sha256File(path) for path in sorted(args.output.iterdir()) if path.is_file()}
    review["annotations"] = notes
    writeJsonAtomic(review, args.output/"review.json")
    print(args.output/"index.html", flush=True)
    return review


if __name__ == "__main__":
    main()
