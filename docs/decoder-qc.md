# Original-video decoder inspection

Job **1147298** completed all four participants and preserved all expected rows.
However, complete frame counts and successful decoder reads do not certify
undamaged image content. Its MJPEG warnings reproduce in JPEG packets taken
directly from the original recordings, independently of GPU inference.

## Confirmed findings

| Participant | Eye | Exact zero-based damaged frame indices |
| --- | --- | --- |
| 301 | eye1 | 20648, 34295, 37924, 47793, 54876, 66063 |
| 302 | eye1 | 39020, 208612, 288493, 334624 |

The offline inspection decoded 1,308 packets across ten warning windows.
All ten listed packets produced decoder messages. Local OpenCV/FFmpeg
reconstructions show partially corrupted, green-filled lower image regions;
the immediately preceding and following images look normal. The alternative
libjpeg decoder conceals the same damage differently. Exact reconstructed pixels
can depend on decoder build/state and are not asserted identical to cluster pixels.
All ten FFmpeg reads returned images, and nine saved pupil confidence values
exceeded 0.3. Confidence filtering alone therefore cannot detect source corruption.

This is a targeted investigation, **not a complete integrity scan**. No additional
warning packets appeared in the sampled windows; damage elsewhere remains possible.
Source sizes, frame counts and packet-to-timestamp alignment were checked. The
complete original videos were not rehashed over the mounted volume. The report
records expected cluster source hashes and individual original packet hashes;
it does not establish whole-file byte equality between the original and HPC copy.

This source-data issue does not require a launcher change, image rebuild or
inference rerun. For analysis, flag the exact rows as source corruption and
exclude their eyelid and pupil measurements. Preserve raw exports, original
timestamps and row counts. Do not treat these frames as blinks or repair them by
re-encoding the videos. Check source identity against the report before applying
these indices to another export. Inspect new cohort warnings separately rather
than assuming these are the only affected recordings.

## Reproduce the review

Use the repository's locked Python environment, with `ffprobe` and `ffmpeg`
available on PATH. Set paths to the original participant recordings and pilot
exports; choose a new review output directory:

```bash
python benchmarks/inspect_decoder_warnings.py \
  --recordings-root /path/to/original/raw \
  --exports-root exports/production-full-pilot \
  --output exports/decoder-qc-1147298/review
```

The tool reads `<participant>/000/eye1.mp4` and `eye1_timestamps.npy`. It supports
full-length, unrotated MJPEG eye1 exports. Select an attempt with `--run-id` if
the export root contains more than one attempt. Add `--verify-source-hash` to
read each full original video and require equality with its cluster source hash;
this can be slow on a network volume.

Progress counters identify approximate search windows only. The tool demuxes
nearby original JPEG packets and aligns their actual PTS values to recorded eye
timestamps, including nonzero first-packet PTS, with a 50-microsecond tolerance.
It rejects uncertain alignment. It decodes each packet with OpenCV's FFmpeg
backend and libjpeg, records native decoder stderr and verifies saved NPZ hashes
before reading model points. No inference, refitting or export modification occurs.

Open `index.html` for the flagged frames and two neighbours on each side, with
raw pixels, saved landmarks and the alternative decoder reconstruction.
`confirmed-frames.csv` contains exact zero-based row flags. `report.json` records
packet byte positions/hashes, messages, timing alignment, source identities,
software provenance and hashes of the review artifacts. Keep these files with
the analysis QC records; the images and internal paths are not a publication package.
