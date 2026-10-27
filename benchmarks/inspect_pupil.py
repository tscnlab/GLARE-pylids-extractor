"""Make reproducible pupil contact sheets and slow-motion clips from saved outputs.

No inference or refitting is performed. The source and bundle hashes must match
the extraction manifest, and frames are decoded sequentially to preserve exact
zero-based frame alignment. Only trusted, locally generated NPZs should be used:
Pylids stores ellipse dictionaries as pickled objects.
"""

import argparse
import csv
import html
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pylidsPipeline.bundle import ffmpegVersion, sha256File, writeJsonAtomic


def classifyFrames(data, cutoff=0.4, minimumPoints=6):
    """Return per-frame fit eligibility and saved positive-geometry status."""
    counts = (np.asarray(data["dlc_confidence"]) > cutoff).sum(axis=1)
    diameter = np.asarray(data["diameter"])
    ellipses = data["ellipse"]
    positive = np.array([
        np.isfinite(e["center"]).all() and np.isfinite(e["axes"]).all()
        and np.all(np.asarray(e["axes"]) > 0) and np.isfinite(e["angle"])
        for e in ellipses
    ]) & np.isfinite(diameter) & (diameter > 0)
    return counts, counts >= minimumPoints, positive


def selectFrames(counts, positive, diameters, seed, bins=10):
    """Select up to six distinct frames per temporal bin with explicit strata.

    Five strata cover accepted fits with >=8 or 6-7 confident points and rejected
    fits with 4-5, 3, or 0-2 points. A sixth example is the largest saved diameter
    in each bin, regardless of the other strata. Empty strata are recorded by
    their absence; sampling never substitutes a different category silently.
    """
    generator = np.random.default_rng(seed)
    selected = []
    masks = {
        "accepted_8plus": positive & (counts >= 8),
        "accepted_6to7": positive & (counts >= 6) & (counts <= 7),
        "rejected_4to5": ~positive & (counts >= 4) & (counts <= 5),
        "rejected_3": ~positive & (counts == 3),
        "rejected_0to2": ~positive & (counts <= 2),
    }
    used = set()
    edges = np.linspace(0, len(counts), bins + 1, dtype=int)
    for binIndex, (start, stop) in enumerate(zip(edges[:-1], edges[1:])):
        candidates = np.flatnonzero(positive[start:stop]) + start
        if len(candidates):
            frame = int(candidates[np.argmax(diameters[candidates])])
            selected.append(dict(frame=frame, bin=binIndex, category="largest_diameter_in_bin"))
            used.add(frame)
        for category, mask in masks.items():
            candidates = np.flatnonzero(mask[start:stop]) + start
            candidates = np.array([int(f) for f in candidates if int(f) not in used], dtype=int)
            if len(candidates):
                frame = int(generator.choice(candidates))
                selected.append(dict(frame=frame, bin=binIndex, category=category))
                used.add(frame)
    return sorted(selected, key=lambda record: record["frame"])


def ellipsePoints(ellipse, count=180):
    """Convert Pylids full axes and degree angle into an image-coordinate outline."""
    theta = np.deg2rad(ellipse["angle"])
    phase = np.linspace(0, 2 * np.pi, count)
    x, y = np.asarray(ellipse["axes"])[:, None] / 2 * [np.cos(phase), np.sin(phase)]
    return np.column_stack((x * np.cos(theta) - y * np.sin(theta),
                            x * np.sin(theta) + y * np.cos(theta))) + ellipse["center"]


def renderFrame(frame, index, data, counts, positive, cutoff, category=""):
    """Return a labelled raw/overlay pair; green points pass the confidence gate."""
    height, width = frame.shape[:2]
    overlay = frame.copy()
    for x, y, confidence in zip(data["dlc_kpts_x"][index], data["dlc_kpts_y"][index],
                                data["dlc_confidence"][index]):
        if not np.isfinite([x, y, confidence]).all():
            continue
        point = (int(round(x)), int(round(y)))
        if confidence > cutoff:
            cv2.circle(overlay, point, 3, (40, 255, 40), 1, cv2.LINE_AA)
        else:
            cv2.drawMarker(overlay, point, (255, 100, 255), cv2.MARKER_TILTED_CROSS, 5, 1)
    if positive[index]:
        points = ellipsePoints(data["ellipse"][index])
        # Clamp only for drawing, so pathological saved ellipses cannot overflow int32.
        points = np.clip(points, -100000, 100000).astype(np.int32)
        cv2.polylines(overlay, [points], True, (0, 230, 255), 1, cv2.LINE_AA)
    result = Image.new("RGB", (2 * width, height + 68), "#171b22")
    result.paste(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), (0, 68))
    result.paste(Image.fromarray(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)), (width, 68))
    drawing = ImageDraw.Draw(result)
    font = ImageFont.load_default(size=13)
    status = "saved fit" if positive[index] else "no fit"
    drawing.text((7, 4), f"Frame {index} | {category}", font=font, fill="white")
    drawing.text((7, 22), f"{status} | >{cutoff:g}: {counts[index]}/16 | "
                 f"mean p={np.mean(data['dlc_confidence'][index]):.3f} | "
                 f"diameter={data['diameter'][index]:.2f}px", font=font, fill="white")
    drawing.text((7, 43), "RAW                       green: above cutoff; pink: excluded; yellow: ellipse",
                 font=font, fill="#cbd5e1")
    return result


def chooseClips(samples, diameters):
    """Choose six inspection contexts across fit strata and recording position."""
    choices = []
    targets = [("accepted_8plus", 0), ("rejected_4to5", 1), ("rejected_0to2", 5),
               ("rejected_4to5", 9), ("accepted_8plus", 9)]
    for category, target in targets:
        candidates = [s for s in samples if s["category"] == category]
        if candidates:
            choices.append(min(candidates, key=lambda s: abs(s["bin"] - target)))
    choices.append(max(samples, key=lambda s: diameters[s["frame"]]))
    return list({s["frame"]: s for s in choices}.values())


def decodeReview(video, output, data, samples, clips, counts, positive, args):
    """Decode in frame order once, writing snapshots, H.264 clips and filmstrips."""
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"Cannot open {video}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != len(counts):
        capture.release()
        raise ValueError("Source video and saved arrays have different frame counts")
    sampleLookup = {s["frame"]: s for s in samples}
    for clip in clips:
        clip.update(start=max(0, clip["frame"] - args.context_frames),
                    stop=min(len(counts), clip["frame"] + args.context_frames + 1))
        clip["file"] = f"clip-{clip['frame']:06d}.mp4"
    active = {}
    strips = {c["frame"]: [] for c in clips}
    last = max(max(sampleLookup), max(c["stop"] - 1 for c in clips))
    try:
        for index in range(last + 1):
            if not capture.grab():
                raise ValueError(f"Video ended before requested frame {index}")
            for clip in clips:
                if index == clip["start"]:
                    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width*2}x{height+68}",
                               "-r", str(args.playback_fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
                               "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                               "-movflags", "+faststart", str(output / clip["file"])]
                    active[clip["frame"]] = subprocess.Popen(command, stdin=subprocess.PIPE)
            if index in sampleLookup or active:
                ok, frame = capture.retrieve()
                if not ok:
                    raise ValueError(f"Could not retrieve frame {index}")
                category = sampleLookup.get(index, {}).get("category", "clip context")
                rendered = renderFrame(frame, index, data, counts, positive, args.cutoff, category)
                if index in sampleLookup:
                    rendered.save(output / f"frame-{index:06d}.png")
                    sampleLookup[index]["source_time_ms"] = float(capture.get(cv2.CAP_PROP_POS_MSEC))
                for center, process in active.items():
                    process.stdin.write(rendered.tobytes())
                    if (index - center) % max(1, args.context_frames // 2) == 0:
                        strips[center].append(rendered.copy())
            for clip in clips:
                if index == clip["stop"] - 1:
                    process = active.pop(clip["frame"])
                    process.stdin.close()
                    if process.wait() != 0:
                        raise RuntimeError("FFmpeg failed to encode a diagnostic clip")
            if index % 25000 == 0:
                print(f"Decoded frame {index}/{last}", flush=True)
    finally:
        capture.release()
        for process in active.values():
            process.stdin.close()
            process.wait()
    for center, frames in strips.items():
        sheet = Image.new("RGB", (width * 2, (height + 68) * len(frames)), "white")
        for row, frame in enumerate(frames):
            sheet.paste(frame, (0, row * (height + 68)))
        sheet.save(output / f"context-{center:06d}.png")


def writeGallery(output, samples, clips, summary, playbackFps):
    """Write twelve-tile contact sheets and a portable local HTML review page."""
    sheets = []
    for page, start in enumerate(range(0, len(samples), 12), 1):
        subset = samples[start:start + 12]
        frames = [Image.open(output / f"frame-{s['frame']:06d}.png") for s in subset]
        width, height = frames[0].size
        sheet = Image.new("RGB", (width * 2, height * 6), "#303640")
        for index, frame in enumerate(frames):
            sheet.paste(frame, ((index % 2) * width, (index // 2) * height))
            frame.close()
        filename = f"contact-sheet-{page}.png"
        sheet.save(output / filename)
        sheets.append(filename)
    sections = [f'<p>{html.escape(json.dumps(summary))}</p>',
                '<p>Stratified diagnostic sample; its proportions do not estimate prevalence. '
                'Green rings: confidence above cutoff. Pink crosses: excluded points. '
                'Yellow: saved ellipse. All frame numbers are zero based.</p>',
                f'<p>Clips play at {playbackFps:g} frames/s for inspection; this is slow motion, '
                'not a source timing measurement.</p>']
    sections += [f'<p><a href="{s}"><img src="{s}" width="100%"></a></p>' for s in sheets]
    sections += [f'<h2>Context around frame {c["frame"]}</h2>'
                 f'<video controls preload="none" width="960" src="{c["file"]}"></video>'
                 f'<p><a href="context-{c["frame"]:06d}.png">Context filmstrip</a></p>' for c in clips]
    (output / "index.html").write_text('<!doctype html><html><meta charset="utf-8">'
        '<title>Pupil fit review</title><body style="background:#171b22;color:white;'
        'font:16px sans-serif;max-width:1400px;margin:auto"><h1>Pupil fit review</h1>'
        + "\n".join(sections) + '</body></html>', encoding="utf-8")


def main():
    """Validate a full-length eye1 bundle and generate an auditable review artifact."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261022)
    parser.add_argument("--cutoff", type=float,
                        help="Saved fitting cutoff; inferred from manifest (legacy exports: 0.4).")
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--context-frames", type=int, default=120)
    parser.add_argument("--playback-fps", type=float, default=30)
    args = parser.parse_args()
    if args.bins < 1 or args.context_frames < 1 or args.playback_fps <= 0:
        parser.error("Require bins/context/fps > 0")
    if shutil.which("ffmpeg") is None:
        parser.error("ffmpeg is required")
    manifest = json.loads((args.bundle / "manifest.json").read_text())
    config = manifest["extraction_config"]
    savedCutoff = config.get("pupil_fit", {}).get("keypoint_confidence_cutoff", .4)
    if args.cutoff is None:
        args.cutoff = savedCutoff
    if not 0 <= args.cutoff <= 1 or args.cutoff != savedCutoff:
        parser.error("Inspection cutoff must match the saved fitting policy; use refit_pupil.py for another cutoff")
    if (config["feature"] != "pupil" or config["eye_id"] != "eye1"
            or config["rotate_180"] or config["test_duration_frames"] is not None):
        parser.error("This diagnostic requires a full-length, unrotated pupil bundle (eye1)")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("Output must be a new or empty directory")
    scriptHash = sha256File(__file__)
    print("Verifying source and NPZ SHA-256 identities...", flush=True)
    sourceHash = sha256File(args.video)
    if sourceHash != manifest["analysis_video"]["sha256"]:
        raise ValueError("Source hash does not match the exact analysed video")
    npz = args.bundle / "dlc_annotation.npz"
    if sha256File(npz) != manifest["npz_sha256"]:
        raise ValueError("NPZ hash mismatch")
    with np.load(npz, allow_pickle=True) as archive:
        data = {key: archive[key] for key in ("dlc_kpts_x", "dlc_kpts_y", "dlc_confidence",
                                             "ellipse", "diameter")}
    counts, eligible, positive = classifyFrames(data, args.cutoff)
    samples = selectFrames(counts, positive, data["diameter"], args.seed, args.bins)
    if not samples:
        raise ValueError("No diagnostic frames available")
    args.output.mkdir(parents=True, exist_ok=True)
    clips = [dict(s) for s in chooseClips(samples, data["diameter"])]
    summary = {"frames": len(counts), "positive_saved_fits": int(positive.sum()),
               "ineligible_frames": int((~eligible).sum()),
               "eligible_without_positive_fit": int((eligible & ~positive).sum()),
               "positive_fit_below_gate": int((~eligible & positive).sum()),
               "sample_count": len(samples), "clip_count": len(clips)}
    print(json.dumps(summary), flush=True)
    decodeReview(args.video, args.output, data, samples, clips, counts, positive, args)
    for sample in samples:
        frame = sample["frame"]
        sample.update(above_cutoff=int(counts[frame]), saved_fit=bool(positive[frame]),
                      mean_confidence=float(data["dlc_confidence"][frame].mean()),
                      diameter=float(data["diameter"][frame]))
    with (args.output / "samples.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(samples[0]))
        writer.writeheader()
        writer.writerows(samples)
    writeGallery(args.output, samples, clips, summary, args.playback_fps)
    report = {"parameters": {k: v for k, v in vars(args).items() if not isinstance(v, Path)},
              "summary": summary, "source_sha256": sourceHash, "npz_sha256": manifest["npz_sha256"],
              "extraction_manifest": manifest, "script_sha256": scriptHash,
              "minimum_points": 6,
              "versions": {"python": platform.python_version(), "numpy": np.__version__,
                           "opencv": cv2.__version__, "pillow": Image.__version__,
                           "ffmpeg": ffmpegVersion()}, "samples": samples, "clips": clips,
              "artifacts_sha256": {p.name: sha256File(p) for p in sorted(args.output.iterdir())}}
    writeJsonAtomic(report, args.output / "review.json")
    print(f"Review written to {args.output / 'index.html'}", flush=True)


if __name__ == "__main__":
    main()
