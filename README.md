# GLARE Pylids exporter

Extract eyelid landmarks/curves and pupil landmarks/ellipses from Pupil Labs
`eye0.mp4` and `eye1.mp4`, using pinned Pylids/DeepLabCut models. Both eyes and
models run by default. Eye0 is rotated 180° with the existing CRF-20 H.264
preparation; eye1 normally uses the original video.

## Setup

Install FFmpeg and uv (0.12.20–0.12.x), then run from this repository:

```bash
ffmpeg -version
uv sync --locked
```

Python 3.10 and all scientific dependencies are pinned. Allow internet access
for initial environment/model installation; the environment is large.

## Local extraction

Inputs contain participant folders, each with exactly one recording eye pair:

```text
raw/300/000/{eye0.mp4,eye1.mp4,eye0_timestamps.npy,eye1_timestamps.npy,info.player.json}
```

Native timestamps and recording-clock metadata are required for publication
exports. Multiple eye videos per participant are refused; no session IDs are
invented. To process the cohort on CPU:

```bash
CUDA_VISIBLE_DEVICES="" uv run --locked python extract_pylids.py \
  --data-folder /path/to/raw/experimental/pupillometry/raw --recursive \
  --output-folder /path/to/raw/experimental/pupillometry/exports/pylids_v1.0.0 \
  --batch-size 8 --pupil-keypoint-cutoff 0.3 --seed 20261022
```

For one participant, supply its folder and omit `--recursive`. `--features
pupil` or `--features eyelid` selects one model. A short installation check adds
`--test-duration-frames 60` and uses a separate output folder; optional
`--test-start-frame N` keeps original source indices. Short checks skip full
source hashing and do not replace full-run validation.

Prepared videos are temporary and shared between the two features, then cleaned
up. `--work-folder /path/to/fast/scratch` can select scratch storage explicitly.
Never run concurrent writers against the same output.

## Cluster extraction (Nyx)

Keep the validated CUDA 12.6 image; only its filename changes. On the cluster,
run this once if the old filename is still present:

```bash
mv -n GLARE-pylids-extractor-cu126.sif GLARE-pylids-extractor.sif
sha256sum GLARE-pylids-extractor.sif
```

The `-n` prevents replacing an existing image. The validated SHA-256 is
`51b8084f1dccba32f8a6be8343a51ba478cdb93b353b277ff892981e9c63dd76`;
if the destination already exists, check its identity before changing either file.
No rebuild is needed. For a genuinely new installation on Linux:

```bash
apptainer build --fakeroot GLARE-pylids-extractor.sif Apptainer.def
```

The recipe pins CUDA 12.6 wheels because Nyx's driver cannot run the CUDA 13
builds. It downloads both checkpoints on CPU. Updated source runs from the
bound checkout through the existing image.

From a clean committed checkout:

```bash
DATA_ROOT=/path/to/raw/experimental/pupillometry/raw \
OUTPUT_ROOT=/path/to/raw/experimental/pupillometry/exports/pylids_v1.0.0 \
sbatch run.sh
```

Both paths are mandatory. The runfile exits with an error if either variable
is unset or empty; there are no default input or output paths.

The runfile expects 24 participants and requests one exclusive node, four GPUs,
32 CPUs, eight threads/32 GiB per worker, 128 GiB total and 48 hours. Batch 8,
pupil cutoff 0.3 and seed 20261022 are explicit near the top of `run.sh`.
Each lane has a separate writable model cache/scratch mount, and starts a fresh
interpreter for each participant. GPU execution is checked and CPU fallback
refused. The four lanes receive disjoint, file-size-balanced participant lists;
there is no saved queue or resume state.

Use `CONTAINER_IMAGE` to override the SIF path. Nyx uses exclusive GPU nodes
without GPU GRES; other clusters may need different Slurm directives.

The destination must be new. Existing measurements are refused; there is no
resume or overwrite mode. On failure, retain diagnostic logs, clean up the failed
export yourself and rerun from the beginning. Internal records stay under
`logs/pylids-JOB/`, outside the published tree: command/runfile, image hash,
GPU inventory and per-lane/per-participant logs and settings. Do not change the
checkout during a run.

## Published output

The supplied output folder is the dataset's `exports/pylids_v1.0.0` directory:

```text
300/
  eye0/
    frame_timestamps.csv
    eyelid/{dlc_annotation.npz,qc.json,manifest.json}
    pupil/{dlc_annotation.npz,qc.json,manifest.json}
  eye1/...
```

Participant IDs are unchanged strings; the original recording ID is in timing
provenance. CSV is UTF-8, comma-delimited, decimal-point numeric data with no
DataFrame index; empty cells mean missing. JSON uses `null` for missing values.

`frame_timestamps.csv` stores `frame_index` (zero-based original source index)
and `pupil_timestamp` (native Pupil synchronized-clock seconds), without FPS
conversion or interpolation. Each bundle's `eye_timing` manifest block records
the CSV/native-input hashes and clock offset. **Unix seconds = pupil_timestamp
+ system_time_offset_s**. Native clock precision is preserved; no date/timezone
is inferred from the numeric native timestamps.

NPZ schema 2.0.0 contains only numeric/boolean arrays and opens with
`numpy.load(path, allow_pickle=False)`. Every array's first dimension is frame:

| Arrays | Meaning |
| --- | --- |
| `frame_index` | Original source index; aligns with the eye timing CSV. |
| `dlc_kpts_x`, `dlc_kpts_y`, `dlc_confidence` | N × 32 eyelid or N × 16 pupil landmarks and their individual DLC scores. |
| `eyelid_x`, `eyelid_up_y`, `eyelid_lo_y` | Eyelid model only: N × S sampled curve grid and y coordinates, pixels. |
| `ellipse_center`, `ellipse_axes`, `ellipse_angle` | Pupil only: N × 2 center and full axis lengths in pixels; N angles in degrees. Unpacked from the original ellipse dictionaries without refitting. |
| `norm_pos`, `diameter`, `confidence` | Pupil only: center divided by image width/height; mean full-axis diameter in pixels; mean landmark confidence. |
| `id` | Original Pupil eye ID (0 or 1). |
| `fit_valid` | Existing structural geometry-validity rule. Does not certify anatomical accuracy. |
| `source_corrupt` | Hash-matched previously confirmed damaged frame. False does not certify an undamaged image; this is not a full corruption scan. |

Coordinates refer to the analysis image, including eye0's rotation. Existing
NaNs and zero-valued failed pupil fits are preserved, with explicit fit flags;
no rows are removed or repaired. Confidence is not calibrated accuracy.
Exclude known corrupted samples and assess fit quality in downstream analyses.

Two verified source hashes have MP4 edit lists that exclude present terminal
JPEGs (314/eye1 and 322/eye0). Only those sources use corrected demuxing; eye1
is remuxed without re-encoding. Other sources keep their decoding/preparation.
Each feature must match the selected original timestamp count and analysis
frame count; an unexpected mismatch fails before publishing its bundle.

Source JPEG damage can trigger decoder warnings while still producing predictions.
Confirmed frames in participants 301, 302, 311, 314, 319 and 324 are flagged by
complete source hash and exact frame index; keep these rows and use
`source_corrupt` to exclude suspect measurements during analysis.

`qc.json` records structural integrity, confidence/fit summaries and known
corruption counts. `manifest.json` records source/output hashes, version/commit,
lockfile, models/software, rotation, fitting and execution settings. Keep all
three bundle files and the shared eye timing CSV together.

## Tests, benchmarks and provenance

```bash
uv run --locked python -m unittest discover -s tests -v
DATA_ROOT=/path/to/pupillometry/raw sbatch benchmarks/run_benchmark.sh
DATA_ROOT=/path/to/pupillometry/raw sbatch benchmarks/run_parallel.sh
```

The first benchmark defaults to a short CPU trial; `DEVICE=cuda sbatch
--partition=gpu --exclusive benchmarks/run_benchmark.sh` runs the GPU variant.
The scaling benchmark compares the same bounded participants on one/four GPUs.
Diagnostic/refitting tools remain in `benchmarks/` and `refit_pupil.py`; they
use separate destinations and never alter original exports. Their `--help`
commands describe inputs. Historical trusted NPZ files may require pickle;
new publication bundles do not.

The single [test and benchmark reference](https://github.com/tscnlab/GLARE-py-feat-extractor/blob/main/docs/tests-and-benchmarks.md)
records actual results and limitations. Seeds do not guarantee bitwise CUDA
or geometry repeatability. Existing exports remain historical evidence.

The cohort exports were produced with release v1.0.0. Release v1.0.1 adds
the licence and citation metadata only; extraction behaviour is unchanged.

Version metadata is prepared as 1.0.1. Commit the tested source before cluster
execution; retain its exact commit and command. After tagging the reviewed
commit `v1.0.1`, append `--require-release` to enforce a clean matching release.
No tag is created by extraction. Show all local options with `--help`.

Reference: Biswas & Lescroart (2024), *A framework for generalizable neural
networks for robust estimation of eyelids and pupils*, doi:10.3758/s13428-023-02266-3.

## Licence

The source code in this repository is released under the [MIT Licence](LICENSE).
Third-party packages, container images and model weights are installed
separately and remain under their own licences.
