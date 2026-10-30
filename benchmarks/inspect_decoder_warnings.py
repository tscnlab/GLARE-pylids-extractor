"""Inspect original MJPEG packets around logged decoder warnings without inference.

Packet PTS values are matched to recorded eye timestamps, including the first
packet's nonzero PTS. No OpenCV frame seeking or fixed-FPS conversion is used.
Only warning windows are scanned; this is not a complete video integrity scan.
"""

import argparse
import csv
import hashlib
import html
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pylidsPipeline.bundle import sha256File, writeJsonAtomic
from pylidsPipeline.provenance import getExtractorProvenance


def warningRegions(path):
    """Group native MJPEG messages by approximate progress count and model pass."""
    groups, current, last, nativeMessages = {}, None, None, 0
    for line in Path(path).read_text(errors="replace").splitlines():
        match = re.match(r"Extracting (eyelid|pupil) for ([^/]+)/([^\s]+)", line)
        if match:
            current, last = match.groups(), None
        if "[mjpeg @" not in line:
            continue
        nativeMessages += 1
        if current is None:
            continue
        message = re.sub(r".*\[mjpeg @ [^]]+\]\s*", "", line)
        progress = re.search(r"(\d+)/(\d+)", line)
        if progress:
            feature, participant, eye = current
            key = (participant, eye, int(progress[1]))
            last = groups.setdefault(key, {"participant": participant, "eye": eye,
                "approximate_frame": int(progress[1]), "logged_total_frames": int(progress[2]), "passes": {}})
        if last is not None:
            last["passes"].setdefault(current[0], []).append(message)
    associated = sum(len(messages) for group in groups.values() for messages in group["passes"].values())
    if associated != nativeMessages:
        raise ValueError(f"Unlocated MJPEG warnings in {path}; inspect the log before assigning frames")
    return list(groups.values())


def probe(video, interval, streams=False):
    """Read bounded packet metadata; preserve stderr and the exact FFprobe command."""
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-read_intervals", interval,
               "-show_packets", "-show_entries", "packet=pts_time,pos,size,flags" +
               (":stream=codec_name,width,height,time_base,start_time,nb_frames" if streams else ""),
               "-of", "json", str(video)]
    if streams:
        command.insert(command.index("-show_entries"), "-show_streams")
    result = subprocess.run(command, capture_output=True, text=True, timeout=180, check=True)
    return json.loads(result.stdout), {"command": command, "stderr": result.stderr}


def packetFrame(packet, timestamps, tolerance=0.00005):
    """Match actual packet PTS to one unique eye row, refusing uncertain alignment."""
    target = float(packet["pts_time"])
    start = int(np.searchsorted(timestamps, target-tolerance, side="left"))
    stop = int(np.searchsorted(timestamps, target+tolerance, side="right"))
    if stop == start or "K" not in packet.get("flags", ""):
        raise ValueError("Packet cannot be aligned safely to an independent MJPEG frame")
    if stop-start != 1:
        raise ValueError("Ambiguous packet-to-eye-timestamp alignment")
    frame = start
    return frame, float(timestamps[frame]-target)


def captureNativeStderr(function):
    """Capture C-library decoder stderr in this serial diagnostic process only."""
    saved = os.dup(2)
    try:
        with tempfile.TemporaryFile() as handle:
            os.dup2(handle.fileno(), 2)
            try:
                value = function()
            finally:
                os.dup2(saved, 2)
            handle.seek(0)
            message = handle.read().decode(errors="replace")
    finally:
        os.dup2(saved, 2)
        os.close(saved)
    return value, message


def decodePacket(payload, temporary):
    """Decode identical JPEG bytes using OpenCV's FFmpeg and libjpeg paths.

    A successful read does not imply undamaged pixels. FFmpeg state/builds can
    affect concealed pixels; these local images are not claimed bit-identical
    to the cluster's decoder output.
    """
    path = Path(temporary)/"packet.jpg"
    path.write_bytes(payload)
    def ffmpegRead():
        """Force the FFmpeg backend used by DLC's video reader."""
        capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
        try:
            ok, frame = capture.read()
            return frame if ok else None
        finally:
            capture.release()
    ffmpegFrame, ffmpegMessage = captureNativeStderr(ffmpegRead)
    jpegFrame, jpegMessage = captureNativeStderr(
        lambda: cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR))
    return ffmpegFrame, jpegFrame, ffmpegMessage, jpegMessage


def modelRows(exports, participant, eye, indices):
    """Read trusted saved keypoints/summary fields at selected rows, without refitting."""
    results = {}
    for feature in ("eyelid", "pupil"):
        folder = Path(exports)/participant/eye/feature
        manifest = json.loads((folder/"manifest.json").read_text())
        if sha256File(folder/"dlc_annotation.npz") != manifest["npz_sha256"]:
            raise ValueError("Saved predictions failed SHA-256 verification")
        keys = ["dlc_kpts_x", "dlc_kpts_y", "dlc_confidence"]
        if feature == "pupil":
            keys += ["diameter", "confidence"]
        with np.load(folder/"dlc_annotation.npz", allow_pickle=False) as archive:
            results[feature] = {key: archive[key][indices] for key in keys}
    return results


def render(frame, jpeg, rows, row, participant, index, flagged, shape=(240, 320)):
    """Show FFmpeg pixels, saved predictions and independent libjpeg reconstruction."""
    height, width = shape if frame is None else frame.shape[:2]
    missing = np.full((height, width, 3), 80, np.uint8)
    raw = frame if frame is not None else missing
    overlay = raw.copy()
    for feature, colour, cutoff in (("eyelid", (255, 220, 0), .2), ("pupil", (30, 130, 255), .3)):
        data = rows[feature]
        for x, y, confidence in zip(data["dlc_kpts_x"][row], data["dlc_kpts_y"][row], data["dlc_confidence"][row]):
            if np.isfinite([x, y, confidence]).all():
                cv2.circle(overlay, (int(round(x)), int(round(y))), 2, colour,
                           -1 if confidence > cutoff else 1, cv2.LINE_AA)
    canvas = Image.new("RGB", (width*3, height+64), "#18212a")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=13)
    draw.text((8, 4), f"{participant} eye1 | frame {index} | {'DECODER WARNING' if flagged else 'adjacent control'}",
              font=font, fill="white")
    lid = float(rows["eyelid"]["dlc_confidence"][row].mean())
    pupil = float(rows["pupil"]["confidence"][row])
    diameter = float(rows["pupil"]["diameter"][row])
    draw.text((8, 23), f"Saved mean confidence: eyelid {lid:.3f}, pupil {pupil:.3f}; pupil diameter {diameter:.1f}px",
              font=font, fill="white")
    for column, (image, label) in enumerate(((raw, "LOCAL FFMPEG PIXELS"), (overlay, "SAVED MODEL POINTS"),
                                            (jpeg if jpeg is not None else missing, "LOCAL LIBJPEG PIXELS"))):
        draw.text((column*width+8, 44), label, font=font, fill="white")
        canvas.paste(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)), (column*width, 64))
    return canvas


def main(arguments=None):
    """Inspect all logged warning windows, saving exact confirmed-frame flags and context."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings-root", type=Path, required=True)
    parser.add_argument("--exports-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", help="Archived .runs attempt ID only.")
    parser.add_argument("--log-folder", type=Path, help="Current production log directory, e.g. logs/pylids-JOB.")
    parser.add_argument("--radius-frames", type=int, default=64)
    parser.add_argument("--context-frames", type=int, default=2)
    parser.add_argument("--verify-source-hash", action="store_true",
                        help="Additionally read each complete original video to compare its cluster hash.")
    args = parser.parse_args(arguments)
    if args.radius_frames < 1 or not 0 <= args.context_frames <= args.radius_frames:
        parser.error("Require a positive scan radius and context between zero and the radius")
    if args.log_folder:
        attempts = [args.log_folder]
    else:
        archive = args.exports_root / ".runs"
        if not archive.is_dir():
            parser.error("Supply --log-folder for the current production workflow")
        attempts = [archive / args.run_id] if args.run_id else sorted(archive.iterdir())
    if len(attempts) != 1:
        parser.error("Select one attempt with --run-id")
    attempt = attempts[0]
    regions = [region for path in sorted(attempt.glob("*.log")) for region in warningRegions(path)]
    if not regions:
        raise ValueError("No bounded MJPEG warning regions found in the selected attempt")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"parameters": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
              "source": getExtractorProvenance(), "script_sha256": sha256File(__file__),
              "opencv_version": cv2.__version__, "opencv_video_build": cv2.getBuildInformation().split("Video I/O:")[1].split("Parallel framework:")[0],
              "ffprobe_version": subprocess.run(["ffprobe", "-version"], capture_output=True, text=True, check=True).stdout.splitlines()[0],
              "regions": regions, "videos": {}, "confirmed_frames": [], "scan_records": []}
    galleries = []
    with tempfile.TemporaryDirectory(prefix="decoder-packets-") as temporary:
        for participant, eye in sorted({(r["participant"], r["eye"]) for r in regions}):
            if eye != "eye1":
                raise ValueError("This diagnostic supports original, unrotated eye1 MJPEG inputs only")
            recording = args.recordings_root/participant/"000"
            video = recording/f"{eye}.mp4"
            timestampsPath = recording/f"{eye}_timestamps.npy"
            timestamps = np.load(timestampsPath, allow_pickle=False).astype(float)
            if not np.isfinite(timestamps).all() or not np.all(np.diff(timestamps) > 0):
                raise ValueError("Eye timestamps must be finite and strictly increasing")
            first, firstProbe = probe(video, "%+#1", streams=True)
            stream = first["streams"][0]
            manifest = json.loads((args.exports_root/participant/eye/"eyelid/manifest.json").read_text())
            config = manifest["extraction_config"]
            if (stream["codec_name"] != "mjpeg" or int(stream["nb_frames"]) != len(timestamps)
                    or manifest["source_video"]["frame_count"] != len(timestamps)
                    or config["rotate_180"] or config["test_start_frame"] != 0 or config["test_duration_frames"] is not None
                    or video.stat().st_size != manifest["input_video_identity"]["size_bytes"]):
                raise ValueError("Original video must match full-length unrotated MJPEG export metadata")
            ptsZero = float(first["packets"][0]["pts_time"])
            packetTimes = timestamps-timestamps[0]+ptsZero
            fullHash = sha256File(video) if args.verify_source_hash else None
            if fullHash is not None and fullHash != manifest["input_video_sha256"]:
                raise ValueError("Original video differs from the cluster source SHA-256")
            videoReport = {"stream": stream, "first_packet_pts_seconds": ptsZero,
                "expected_cluster_source_sha256": manifest["input_video_sha256"], "verified_source_sha256": fullHash,
                "source_bytes": video.stat().st_size, "timestamp_sha256": sha256File(timestampsPath),
                "cluster_log_sha256": sha256File(attempt/f"{participant}.log"), "probes": [firstProbe]}
            payloads, scans = {}, {}
            with video.open("rb") as handle:
                for region in [r for r in regions if r["participant"] == participant and r["eye"] == eye]:
                    centre = region["approximate_frame"]
                    start, end = max(0, centre-args.radius_frames), min(len(timestamps)-1, centre+args.radius_frames)
                    duration = packetTimes[end]-packetTimes[start]+.02
                    packets, details = probe(video, f"{packetTimes[start]:.6f}%+{duration:.6f}")
                    videoReport["probes"].append(details)
                    packets = packets["packets"]
                    if not packets:
                        raise ValueError("FFprobe returned no candidate packets")
                    beginning = min(int(p["pos"]) for p in packets)
                    ending = max(int(p["pos"])+int(p["size"]) for p in packets)
                    handle.seek(beginning); block = handle.read(ending-beginning)
                    if len(block) != ending-beginning:
                        raise ValueError("Truncated source packet read")
                    for packet in packets:
                        index, error = packetFrame(packet, packetTimes)
                        if index in scans:
                            continue
                        offset, size = int(packet["pos"]), int(packet["size"])
                        payload = block[offset-beginning:offset-beginning+size]
                        if not payload.startswith(b"\xff\xd8"):
                            raise ValueError("Expected a self-contained JPEG packet")
                        ffmpeg, jpeg, ffmsg, jpgmsg = decodePacket(payload, temporary)
                        flagged = bool(ffmsg or jpgmsg or ffmpeg is None or jpeg is None)
                        scans[index] = {"participant": participant, "eye": eye, "frame_index": index,
                            "packet_pts_seconds": float(packet["pts_time"]), "pts_match_error_seconds": error,
                            "seconds_from_recording_first_frame": float(timestamps[index]-timestamps[0]),
                            "packet_offset": offset, "packet_size": size,
                            "packet_sha256": hashlib.sha256(payload).hexdigest(), "decoder_warning": flagged,
                            "ffmpeg_decoded": ffmpeg is not None, "libjpeg_decoded": jpeg is not None,
                            "ffmpeg_message": ffmsg, "libjpeg_message": jpgmsg}
                        payloads[index] = payload
                    print(f"Scanned {participant}/{eye} near {centre}", flush=True)
            bad = sorted(index for index, row in scans.items() if row["decoder_warning"])
            selected = sorted({index+offset for index in bad for offset in range(-args.context_frames, args.context_frames+1)
                               if index+offset in scans})
            rows = modelRows(args.exports_root, participant, eye, selected) if selected else {}
            for row, index in enumerate(selected):
                ffmpeg, jpeg, _, _ = decodePacket(payloads[index], temporary)
                stem = f"{participant}-{eye}-{index:06d}"
                (args.output/f"{stem}.jpg").write_bytes(payloads[index])
                render(ffmpeg, jpeg, rows, row, participant, index, index in bad,
                       (int(stream["height"]), int(stream["width"]))).save(args.output/f"{stem}.png")
                scans[index].update(eyelid_mean_confidence=float(rows["eyelid"]["dlc_confidence"][row].mean()),
                                    pupil_mean_confidence=float(rows["pupil"]["confidence"][row]),
                                    pupil_diameter_px=float(rows["pupil"]["diameter"][row]))
            for index in bad:
                images = [Image.open(args.output/f"{participant}-{eye}-{other:06d}.png")
                          for other in selected if abs(other-index) <= args.context_frames]
                sheet = Image.new("RGB", (images[0].width, sum(image.height for image in images)), "#18212a")
                top = 0
                for image in images:
                    sheet.paste(image, (0, top));top += image.height;image.close()
                name = f"context-{participant}-{eye}-{index:06d}.png";sheet.save(args.output/name)
                galleries.append(f'<h2 id="case-{participant}-{index}">{participant} {eye}: frame {index}</h2><p>{html.escape(scans[index]["ffmpeg_message"])}</p>'
                                 f'<a href="{name}"><img loading="lazy" src="{name}" width="100%"></a>')
            videoReport.update(scanned_packets=len(scans), confirmed_frames=bad,
                               source_warning_not_reproduced=not bool(bad))
            report["videos"][f"{participant}/{eye}"] = videoReport
            report["scan_records"].extend(scans[index] for index in sorted(scans))
            report["confirmed_frames"].extend(scans[index] for index in bad)
    fields = ["participant", "eye", "frame_index", "seconds_from_recording_first_frame", "packet_offset", "packet_size", "packet_sha256",
              "ffmpeg_decoded", "libjpeg_decoded", "eyelid_mean_confidence", "pupil_mean_confidence", "pupil_diameter_px"]
    with (args.output/"confirmed-frames.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader();writer.writerows(report["confirmed_frames"])
    count = len(report["confirmed_frames"])
    table = "".join(f'<tr><td>{row["participant"]}</td><td><a href="#case-{row["participant"]}-{row["frame_index"]}">{row["frame_index"]}</a></td>'
                    f'<td>{row["seconds_from_recording_first_frame"]:.3f}</td><td>{row["pupil_mean_confidence"]:.3f}</td></tr>'
                    for row in report["confirmed_frames"])
    (args.output/"index.html").write_text(f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Decoder warning inspection</title>
<style>body{{font:16px/1.5 system-ui;background:#17212b;color:#edf3fa;max-width:1100px;margin:30px auto;padding:0 16px}}a{{color:#8ed1ff}}
table{{border-collapse:collapse}}td,th{{text-align:left;border-bottom:1px solid #425263;padding:6px 18px}}</style>
<h1>Original-video decoding warnings</h1><p>{count} exact frames reproduced decoder warnings/failures in the scanned original-video windows.</p>
<table><tr><th>Participant</th><th>Zero-based frame</th><th>Seconds from first eye frame</th><th>Saved pupil confidence</th></tr>{table}</table>
<p>Each group shows two preceding frames, the flagged frame and two following frames where available.
Panels: local FFmpeg reconstruction; saved model points on those pixels; local libjpeg reconstruction.
Filled points exceed their feature cutoff; hollow points do not. No models were rerun.</p>
<p>The JPEG packets are read from the original MP4 at their demuxed byte positions. Packet timestamps are
matched to original eye timestamps with a 50-microsecond tolerance, including the first packet's nonzero PTS.
Progress counters identify search windows only; they are not exact damaged-frame labels.</p>
<p>Malformed JPEG data can produce images with the correct dimensions and plausible model scores.
The two decoders can conceal the same damage differently. Local reconstructed pixels are not asserted
bit-identical to the cluster's decoder output. Treat flagged measurements as suspect regardless of confidence.</p>
<p>This is a targeted scan, not a complete video integrity assessment. Unless the explicit full-hash option was used,
original file size and frame count were checked, but the full original video was not rehashed against the cluster copy.</p>
<p><a href="confirmed-frames.csv">Exact zero-based frame flags</a> · <a href="report.json">Packet hashes, messages and provenance</a></p>
{''.join(galleries)}</html>''', encoding="utf-8")
    report["artifacts_sha256"] = {p.name: sha256File(p) for p in sorted(args.output.iterdir()) if p.is_file()}
    writeJsonAtomic(report, args.output/"report.json")
    print(f"Confirmed {count} frames; report: {args.output/'index.html'}", flush=True)
    return report


if __name__ == "__main__":
    main()
