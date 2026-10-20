# GLARE-pylids-extractor

Extract eyelid and pupil measurements from raw Pupil Labs `eye0.mp4` and
`eye1.mp4` videos with [Pylids](https://github.com/piecesofmindlab/pylids).
Every raw NPZ export is accompanied by machine-readable quality-control and
provenance files so results can be checked, moved, and reproduced.

The extractor searches participant folders recursively, rotates `eye0` by 180
degrees, and runs the eyelid model before the pupil model. CPU execution works
without a dedicated GPU; compatible GPUs can be used by the underlying
PyTorch/DeepLabCut stack.

## Requirements

- macOS, Linux, or Windows
- [uv](https://docs.astral.sh/uv/) 0.12.20 through 0.12.x
- FFmpeg available on `PATH`
- Internet access during installation and model download (or image build)

The Pylids/DeepLabCut stack is pinned to Python 3.10. The included
`.python-version` lets uv select or download a compatible interpreter.

Install FFmpeg with the normal package manager for your platform, for example:

| Platform | Typical installation |
| --- | --- |
| macOS with Homebrew | `brew install ffmpeg` |
| Ubuntu/Debian | `sudo apt-get install ffmpeg` |
| Windows | Install a shared FFmpeg build and add its `bin` folder to `PATH` |

Confirm the installation in a new terminal:

```bash
ffmpeg -version
```

From the repository folder, create the exact environment recorded in
`uv.lock`:

```bash
uv sync --locked
```

This environment is intentionally large because Pylids uses DeepLabCut and
PyTorch. Model weights are downloaded and cached on the first extraction.

### Download models when building a cluster image

After installing the locked environment, run:

```bash
uv run --locked python install_models.py
```

This downloads `pytorch-eyelid-v1` and `pytorch-pupil-v1` through Pylids and
loads their selected DeepLabCut checkpoints on CPU. It needs neither a GPU
nor an input video. Missing configurations, missing checkpoints, and model
loading failures stop the build with a nonzero exit status. Complete caches
are reused; an incomplete existing model directory fails validation instead
of being silently accepted. No additional dependencies are needed.

On Linux, Pylids uses `$XDG_CONFIG_HOME/pylids`, defaulting to
`~/.config/pylids`. Choose an image location explicitly to avoid downloading
into the build user's home. The included `Apptainer.def` uses
`XDG_CONFIG_HOME=/opt/pylids-config` during building and at runtime. It bundles
the source, locked environment, FFmpeg, and models using a digest-pinned uv
0.12.20/Python 3.10 Debian Trixie slim base. Build from the repository root on
a Linux machine matching the cluster's CPU architecture, with internet access
and Apptainer fakeroot support:

```bash
apptainer build --fakeroot pylids.sif Apptainer.def
apptainer test --cleanenv pylids.sif
```

The build loads both selected checkpoints on CPU and checks OpenCV, PyTorch,
FFmpeg, and the command-line entry point. It does not need a GPU. Only required
source files are copied; the host `.venv` and Git history are excluded.
Build-time uv downloads are not retained as a second package cache.

Keep this cache at the same **container path** when extracting: Pylids writes
absolute project paths into the downloaded DeepLabCut configuration files.
Pylids also copies `weights_index.txt` into the cache on every import, so a
read-only SIF needs a writable copy of the bundled cache mounted there. For
example, make a separate copy for each job on writable scratch storage:

```bash
job_cache=$(mktemp -d "${TMPDIR:-/tmp}/pylids-config.XXXXXX")
apptainer exec --cleanenv --bind "$job_cache:/model-cache" pylids.sif \
    cp -R /opt/pylids-config/. /model-cache/
apptainer run --cleanenv --bind "$job_cache:/opt/pylids-config" \
    --bind /path/to/raw:/data:ro --bind /path/to/exports:/exports \
    pylids.sif --data-folder /data/300 --output-folder /exports \
    --test-duration-frames 60
```

Create the host output directory first and adjust the input/output mounts for
the cluster. The copy uses models already in the image and needs no download.
Use separate cache copies for concurrent jobs and remove them after completion.
Before submitting full jobs, run a short extraction with network access disabled
to verify the complete runtime setup. Add Apptainer's `--nv` option for CUDA
jobs; device selection remains controlled by the Pylids/DeepLabCut stack.

Keep the built SIF with your exports: base-image digests and `uv.lock` pin the
base and Python packages, while OS updates and downloaded model weights may
change between builds.

Bundled source uses archive provenance because the image excludes `.git`.
For exact Git provenance and `--require-release`, mount a clean, appropriately
tagged checkout at `/src:ro` and execute
`/app/.venv/bin/python /src/extract_pylids.py` with `apptainer exec`, retaining
the writable model-cache mount. Keep `/app` intact so the bundled environment
and models remain available.

## Input selection

Each participant must contain exactly one `eye0.mp4` and one `eye1.mp4`. The
files may be nested anywhere below the participant folder. Hidden files and
hidden directories are ignored.

One participant:

```bash
uv run --locked python extract_pylids.py --data-folder "/path/to/raw/300" --output-folder "/path/to/pylids_exports"
```

Several selected participants:

```bash
uv run --locked python extract_pylids.py --data-folder "/path/to/raw/300" "/path/to/raw/305" "/path/to/raw/312" --output-folder "/path/to/pylids_exports"
```

Every participant below a common root:

```bash
uv run --locked python extract_pylids.py --data-folder "/path/to/raw" --output-folder "/path/to/pylids_exports" --recursive
```

With `--recursive`, the first directory below each data root is the participant
ID. A layout such as
`raw/300/session/pupillometry/000/eye0.mp4` is therefore supported.

## Feature selection

Both models run by default. Select only one when needed:

```bash
uv run --locked python extract_pylids.py --data-folder "/path/to/raw/300" --output-folder "/path/to/pylids_exports" --features eyelid
```

```bash
uv run --locked python extract_pylids.py --data-folder "/path/to/raw/300" --output-folder "/path/to/pylids_exports" --features pupil
```

The pinned models are `pytorch-eyelid-v1` and `pytorch-pupil-v1`.

## Output and integrity checks

Each eye/model export is a three-file bundle:

```text
pylids_exports/
  300/
    eye0/
      eyelid/
        dlc_annotation.npz
        qc.json
        manifest.json
      pupil/
        dlc_annotation.npz
        qc.json
        manifest.json
    eye1/
      eyelid/
        dlc_annotation.npz
        qc.json
        manifest.json
      pupil/
        dlc_annotation.npz
        qc.json
        manifest.json
```

`qc.json` reports:

- structural integrity and consistent array frame counts;
- every array's shape, data type, and finite-value coverage;
- mean and median DLC confidence;
- frames below the documented confidence threshold;
- valid and invalid eyelid or pupil fit counts.

`integrity_status: "pass"` means the required arrays are present and
structurally consistent. `quality_status: "warning"` means the export is
readable but warrants inspection, for example because no valid fits were
produced.

### Every field in `dlc_annotation.npz` (schema 1.1.0)

This extractor creates **no CSV files**. Measurements are the unchanged NumPy
arrays produced by the pinned Pylids implementation, in `dlc_annotation.npz`.
The following is the complete field dictionary for the two configured models.
`N` is the number of analyzed frames, `K` is 32 eyelid keypoints or 16 pupil
keypoints, and `S` is 100 samples along each fitted eyelid curve.

| Field | Present in | Shape / units | Meaning |
| --- | --- | --- | --- |
| `dlc_kpts_x` | Both | N × K, pixels | Raw DLC keypoint horizontal coordinates, in model keypoint order. |
| `dlc_kpts_y` | Both | N × K, pixels | Raw DLC keypoint vertical coordinates; image y increases downwards. |
| `dlc_confidence` | Both | N × K, score | DLC likelihood for each keypoint, conventionally 0–1. Not pupil-fit validity. |
| `eyelid_up_y` | Eyelid | N × S, pixels | Fitted upper-eyelid y values at the corresponding `eyelid_x` positions. |
| `eyelid_lo_y` | Eyelid | N × S, pixels | Fitted lower-eyelid y values at the corresponding `eyelid_x` positions. |
| `eyelid_x` | Eyelid | N × S, pixels | Horizontal sampling grid for both curves; the pinned fitter samples from the minimum keypoint x minus 10 to the maximum plus 10. |
| `ellipse` | Pupil | N, object dictionaries | One fitted pupil ellipse per frame; all three nested fields are defined below. |
| `confidence` | Pupil | N, score | Arithmetic mean of the 16 pupil-keypoint DLC confidences, not a separate calibrated fit confidence. |
| `norm_pos` | Pupil | N × 2, dimensionless | Ellipse center `[x / image_width, y / image_height]`, as computed by Pylids; y is not inverted. |
| `diameter` | Pupil | N, pixels | Mean of the two full ellipse-axis lengths: `(axes[0] + axes[1]) / 2`. Not millimetres. |
| `id` | Both | N, integer | Pupil Labs eye ID: 0 for `eye0`, 1 for `eye1`. |

| Nested `ellipse` field | Units | Meaning |
| --- | --- | --- |
| `center` | Pixels | `[x, y]` of the fitted ellipse center. |
| `axes` | Pixels | `[2a, 2b]`, the two full axis lengths, not semi-axes; do not assume the first is always the major axis. |
| `angle` | Degrees | Ellipse rotation parameter, converted from the fitter's radians. |

All coordinates refer to the **analysis image**: `eye0` is rotated 180° before
inference, whereas `eye1` is not. The fields are not transformed back to the
unrotated source image. Failed eyelid fits are retained as NaN curves. The
pinned pupil fitter can return zero center/axes/diameter for a failed fit;
nonzero confidence alone does not make that fit valid. Consult `qc.json` and
retain these failures for explicit downstream filtering.

No explicit `frame_index` or `timestamp` array is added by this wrapper. Array
row `i` corresponds to frame `i` of the analyzed eye video, starting at zero.
A short test may start at source frame `N`; its array row `i` then corresponds
to source frame `N + i`. The zero-based `N` is recorded as `test_start_frame`
in the manifest.
Synchronization with eye-camera timestamps is a downstream step; do not align
a short test by stretching its rows across the entire recording. Eyelid
aperture is also a downstream calculation, not an exported field.

Although both Pylids estimation flags are enabled, each configured model only
produces its own geometry: the eyelid bundle does not contain pupil fields and
the pupil bundle does not contain eyelid curves. The wrapper does not request
Pylids' optional timestamp input or auxiliary DLC CSV/video outputs. Array
names, actual shapes and data types for a particular export are also enumerated
in `qc.json` under `array_summaries`.

`manifest.json` records the source-video hash, output hashes, model and package
versions and source revision, FFmpeg version, operating system, machine
architecture, video frame/dimension metadata, rotation, test frame bounds, and
extraction settings. It also records the extractor version, exact Git commit and tags,
clean/dirty source fingerprint, and `uv.lock` SHA-256 hash. The raw source path
is not stored; only its file name and identity are recorded.

The NPZ and QC files are created in a staging directory and validated before
publication. The manifest is written last. A previous export is reused only
when all three files exist, their hashes match, and the source and settings are
identical. An incomplete, altered, or older-format export raises an error
instead of being silently accepted.

Replace a conflicting export explicitly:

```bash
uv run --locked python extract_pylids.py --data-folder "/path/to/raw/300" --output-folder "/path/to/pylids_exports" --overwrite
```

Earlier development exports are not migrated. Use a fresh output folder or
explicitly regenerate them with `--overwrite` when the export contract changes.

## Short validation runs

Analyze a short segment of each video before committing to a full run:

```bash
uv run --locked python extract_pylids.py \
  --data-folder "/path/to/raw/300" --output-folder "/path/to/test_exports" \
  --test-start-frame 1200 --test-duration-frames 600 --overwrite
```

`--test-start-frame` is zero-based and defaults to `0`.
`--test-duration-frames` is the number of frames to analyze and defaults to all
remaining frames. The frame count, start frame, and transformed-video hash are
recorded in the manifest, so a short test export cannot be mistaken for a full
export. Short runs use source
file size and modification time rather than reading each multi-gigabyte source
in full just to hash it; the shortened analysis video is still hashed. Full
extractions hash each raw eye video once and reuse that hash across both models.

## Verified final extractions

Every export records an `extractor_release` block. It is sufficient to identify
the exact commit even during development, including a fingerprint of uncommitted
changes. For final research exports, use a clean, version-tagged checkout and
enable the release guard:

```bash
uv run --locked python extract_pylids.py --data-folder "/path/to/raw" --output-folder "/path/to/pylids_exports" --recursive --require-release
```

The guard runs before model loading and refuses an uncommitted, untagged, or
unlocked checkout. All extractors use `0.x.x` development versions until they
are ready for their first stable `1.0.0` releases. Development tags identify
reproducible snapshots, not a backward-compatibility promise.

At stable release preparation, align the package version and lockfile with
`1.0.0`, test and commit the source, then tag that commit `v1.0.0` and publish it. The
release guard requires the tag matching the package version to point at `HEAD`.
A verified manifest records that release ID, `is_release: true`, the full
commit hash and lockfile hash. Keep `manifest.json` with every exported dataset.

## Work cache and performance

Rotated and shortened analysis videos are cached in
`<output-folder>/.pylids-work`. The cache records the source hash and transform
settings. Put it on fast local storage when the export destination is a network
volume:

```bash
uv run --locked python extract_pylids.py --data-folder "/path/to/raw/300" --output-folder "/network/exports" --work-folder "/local/pylids-work"
```

The default DLC batch size is 8. Reduce it on machines with limited memory:

```bash
uv run --locked python extract_pylids.py --data-folder "/path/to/raw/300" --output-folder "/path/to/pylids_exports" --batch-size 2
```

Do not run two processes that write the same participant, eye, and feature
folder simultaneously. Separate participants or output roots are safe to run
independently.

## Troubleshooting

- **FFmpeg not found:** open a new terminal after installation and verify
  `ffmpeg -version`.
- **Out of memory:** lower `--batch-size`; close other GPU-heavy applications;
  use CPU execution if required by the local DeepLabCut configuration.
- **First run appears slow:** importing DeepLabCut and downloading model
  weights can take several minutes.
- **Output conflict:** inspect the existing manifest and QC first, then use
  `--overwrite` only when replacement is intended.
- **Paths containing spaces:** quote paths as shown in the examples.

Show all script arguments:

```bash
uv run --locked python extract_pylids.py --help
```

## Python API

```python
from pylidsPipeline.batch import extractDataFolders

results = extractDataFolders(
    dataFolders=["/path/to/raw/300", "/path/to/raw/305"],
    outputFolder="/path/to/pylids_exports",
    features=("eyelid", "pupil"),
    overwrite=False,
    testStartFrame=0,
    testDurationFrames=None,
    requireRelease=True,
)
```

## Tests

```bash
uv run --locked python -m unittest discover -s tests -v
```

## Pylids reference

Biswas, A., Lescroart, M.D. A framework for generalizable neural networks for robust estimation of eyelids and pupils. Behav Res 56, 3959–3981 (2024). https://doi.org/10.3758/s13428-023-02266-3
