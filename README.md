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

### Cluster image

`Apptainer.def` installs the locked Python 3.10 dependencies, FFmpeg, and both
Pylids models. It copies only `pyproject.toml`, `uv.lock`, and the standalone
`install_models.py`. Linux resolves torch 2.12.0 and torchvision 0.27.0 from
the explicit PyTorch CUDA 12.6 index. This avoids the CUDA 13 builds that
failed on Nyx's 570-series driver. Other platforms retain their normal PyPI
packages. The image build checks both wheel versions and the CUDA build
version before installing/loading models; it does not require a GPU.

Build on Linux from the repository root, keeping the earlier image for
reference:

```bash
apptainer build --fakeroot GLARE-pylids-extractor-cu126.sif Apptainer.def
```

Run the current checkout using the image's Python environment. Pylids writes
its index on import, so copy the bundled model cache to writable job storage
and mount it at the original container path:

```bash
job_cache=$(mktemp -d "${TMPDIR:-/tmp}/pylids-config.XXXXXX")
apptainer exec --cleanenv --bind "$job_cache:/model-cache" GLARE-pylids-extractor-cu126.sif \
    cp -R /opt/pylids-config/. /model-cache/
apptainer exec --cleanenv --bind "$PWD:/src:ro" \
    --bind "$job_cache:/opt/pylids-config" GLARE-pylids-extractor-cu126.sif \
    /app/.venv/bin/python /src/extract_pylids.py \
    --data-folder /data/300 --output-folder /exports
```

Bind your input/output directories as needed. Use a separate writable cache for
each job and remove it afterward. Keep `/opt/pylids-config` as the container
path because the DeepLabCut configurations contain absolute project paths.

Code changes only require updating the checkout. Rebuild for dependency or
model changes. The installer downloads and loads both checkpoints on CPU
during building; no GPU or input video is needed. Add `--nv` to Apptainer for
CUDA jobs.

After rebuilding, rerun both smoke tests with the same new image. CPU-only
model loading during the build does not validate a CUDA kernel on Nyx:

```bash
export CONTAINER_IMAGE="$PWD/GLARE-pylids-extractor-cu126.sif"
export DATA_ROOT=/path/to/participant-root
sbatch benchmarks/run_benchmark.sh
DEVICE=cuda sbatch --partition=gpu --exclusive benchmarks/run_benchmark.sh
```

The installer uses Figshare's direct download endpoint, preserving Pylids'
model IDs and private-link parameters. The website links in the pinned Pylids
index can return HTML instead of ZIP files and cause `zipfile.BadZipFile`.

## Input selection

For the resumable HPC queue with explicit GPU/thread controls, see
[the production launcher guide](docs/production.md). It uses the existing SIF
and the tested batch-8/eight-thread baseline. Start with its bounded smoke test,
then validate four simultaneous full-length workers before the whole cohort.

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

## Pupil fitting cutoff and later reanalysis

Pupil ellipse fitting now includes keypoints whose DLC confidence is **strictly
greater than 0.3**, with at least six eligible points required. This replaces
the pinned Pylids default of 0.4. Eyelid fitting is unchanged. Override the pupil
cutoff explicitly when extracting:

```bash
uv run --locked python extract_pylids.py \
  --data-folder /path/to/raw/300 --output-folder /path/to/pylids_exports \
  --pupil-keypoint-cutoff 0.4
```

The effective policy is recorded in
`manifest.json` → `extraction_config.pupil_fit`, including the cutoff, strict
comparison, six-point minimum and non-RANSAC ellipse method. Pupil manifests
also record fitting dependency versions and SciPy distribution metadata.
Different cutoffs cannot silently reuse the same pupil bundle; changing only
this option does not alter eyelid settings. The cutoff controls which **individual
keypoints enter the fit**. It does not change the exported mean confidence or
the separate QC low-confidence warning threshold.

**Existing full exports can be refitted without videos, models, or a GPU.** Each
NPZ retains all 16 pupil keypoint coordinates and confidence scores for every
frame, including failed or rejected fits. To derive another cutoff for an
entire exported cohort:

```bash
uv run --locked python refit_pupil.py \
  --input-folder /path/to/original_exports \
  --output-folder /path/to/refitted_exports_cutoff_02 \
  --pupil-keypoint-cutoff 0.2
```

The input may instead be a single `300/eye1/pupil` bundle. Cohort refitting
preserves the input's relative participant/eye/pupil layout and processes
**every saved row**, without the diagnostic gallery's 60-frame limit. It writes
only pupil bundles. Original exports and eyelid bundles remain untouched. The
output root must be new and must not overlap the input tree; there is no
in-place overwrite option. Use separate output roots for sensitivity analyses.

Only `ellipse`, `diameter` and `norm_pos` are recomputed. Keypoints, both
confidence arrays, eye IDs and any timestamp arrays keep their original values
and order. Eye0 coordinates remain in the already-rotated analysis frame;
refitting does not rotate data or reinterpret source frame indices. Failed
fits remain explicit zero geometry. QC is recomputed, and the new manifest
records `operation: pupil_refit`, the new cutoff and software/source provenance,
parent NPZ/QC/manifest hashes, and the complete original parent manifest. It
cannot be silently reused as a fresh model extraction. Keep all three files
with each original and derived dataset; `--require-release` is available for
final refits from a clean, version-tagged checkout.

The review-gallery tools also read the saved fitting cutoff from the manifest
(older exports use the historical 0.4 default), so new 0.3 exports can be
inspected and compared without labelling their geometry as a 0.4 baseline.

Refitting changes geometry from the **same predictions**. Different model
weights or image preprocessing require inference again, and a lower cutoff
cannot reconstruct a pupil boundary that the model did not predict accurately.
No dependency/model change or image rebuild is needed for this cutoff update:
run the updated checkout through the existing SIF. For the controlled 0.4/0.3/0.2
comparison and the local macOS SciPy-wheel workaround, see
[the benchmark guide](docs/benchmarks.md#offline-pupil-cutoff-comparison-2026-10-27).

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

For the cluster investigation, prioritized optimization targets, and short
CPU/GPU and batch-size trials, see [the benchmark guide](docs/benchmarks.md).
The benchmark workflow records actual DLC device/batch settings, stage timings,
memory, and output differences. Production settings await cluster measurements.
Batch 8 has been retained after repeated cluster tests. The next scaling
benchmark is `sbatch benchmarks/run_parallel.sh`: the same four participants
on one versus four GPUs, with isolated containers and a paired output audit.
That benchmark achieved 3.94× scaling. The next validation is the
[full-length pilot](docs/benchmarks.md#full-length-pilot-one-complete-participant):
`FRAMES=0` with `benchmarks/run_benchmark.sh` analyzes each complete eye video
with full source hashes and stores results in `exports/pilot-<job-id>/`.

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
