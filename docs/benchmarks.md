# Pylids cluster optimization: investigation and first benchmarks

Status: first cluster smoke tests reviewed, 2026-10-23. CPU extraction passed;
GPU execution is blocked by the image/driver combination described below.
**No cluster speedup or production configuration has been established.**
Keep the existing extractor defaults
until these short measurements identify a useful change. The timestamp and
Py-Feat repositories provide the pattern: compatibility check, small screen,
repeat the winner, then test independent participant workers. Their winning
settings are not evidence for Pylids.

## First smoke results: jobs 1146301 and 1146302

Both jobs requested participant 300, first 60 frames per eye, both models,
batch 8, eight native threads, and seed `20261022`. Both used source commit
`6393abc80cfbec5012fdaee6c44d904910c3bb35`, lockfile SHA-256
`afacb10c272b182d56d035e5ca58aa34d7121b1bead3482c52fad8ad461efe26`,
and SIF SHA-256
`ea2cad797b3ddefb000d4914eb4b1acc78e7ea680feb2a5db562be567e31f1f4`.
Source videos are 320 × 240; eye0 has 379,123 frames and eye1 has 356,579.

| Measurement | CPU: 1146301, compute-16 | GPU: 1146302, gpu-1 |
| --- | --- | --- |
| Result | Complete; all four runners verified on CPU | Failed during CUDA availability check; no runners or exports |
| Extraction wall time, both eyes/models | 15.742 s | No measurement |
| Initialization, including imports | 17.199 s | No completed measurement |
| Python elapsed before final report | 32.971 s | No completed measurement |
| Timed `srun` wall time in Slurm log | 36.293 s | 6.110 s to failure; not throughput |
| Python peak RSS | 1.334 GiB | Not measured |

CPU stage times were 11.752 s in video decoding/preprocessing/inference
(74.7% of extraction), 1.426 s model loading (9.1%), 0.773 s keypoint setup/I/O
(4.9%), 0.729 s bundle validation/publication (4.6%), 0.526 s geometry/assembly/NPZ
(3.3%), 0.483 s clip preparation (3.1%), and 0.052 s other work (0.3%).
Extraction throughput was 7.623 eye frames/s with both models included.
This is a single short run with startup overhead, not sustained full-run
throughput. The measured CPU pipeline suggests prioritizing GPU inference
before rewriting geometry fitting or file publication; the video stage does
include CPU decoding/transforms and is not entirely GPU-accelerable work.

The CPU NPZ/QC hashes and archive integrity were checked using `auditTrial` in
`benchmarks/benchmark_pylids.py`. QC was also recomputed with `buildQc` from
every saved NPZ and matched the saved JSON exactly. All four bundles contain
60 frames with 60 structurally valid fits. Mean eyelid confidence was 0.447
(eye0) and 0.351 (eye1); every eyelid frame was below the wrapper's 0.5
low-confidence threshold. Mean pupil confidence was 0.593 and 0.561, with no
frames below that threshold. Producing valid geometry does not establish
measurement accuracy, even when the aggregate `quality_status` says `pass`.

The GPU image reports `torch==2.12.0+cu130`, CUDA build 13.0. The host has four
16-GiB Quadro RTX 5000 GPUs and NVIDIA driver 570.124.06 (`nvidia-smi` reports
CUDA 12.8). PyTorch explicitly reports that the driver is too old; the harness
correctly refused CPU fallback. Recorded GPU samples stayed at 0% utilization
and 1 MiB memory per device. NVIDIA documents a minimum driver of 580 for
[CUDA 13.x minor-version compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html).
The failed job says nothing about GPU speed or CPU/GPU numerical agreement.

The locked Linux environment now explicitly selects CUDA 12.6 builds from
the PyTorch index; torch 2.12.0 and torchvision 0.27.0 are unchanged upstream
versions. The image recipe rejects a different CUDA/wheel version at build
time before installing the models. This follows the official
[PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/)
and is a candidate compatibility fix, pending a rebuilt image and cluster
validation. Build `GLARE-pylids-extractor-cu126.sif` as described in the
[README](../README.md#cluster-image), then set `CONTAINER_IMAGE` to that new
file. Validate the actual CUDA kernel and both models on Nyx; rerun the CPU and GPU
smoke tests with that same rebuilt image before starting the batch screen.
The current CPU result remains a historical baseline for the original image.

Evidence is under `exports/benchmark-1146301/`, `exports/benchmark-1146302/`,
and `exports/slurm-114630{1,2}.out`. These copied cluster artifacts are ignored
by Git; keep them with the report when transferring results. Production
extraction settings remain unchanged; the CUDA wheel selection and image
build validation were updated after diagnosing this failure.

## What actually runs

The source review used Pylids revision
`b16798461ff41499fedf03d15934b4d0d5193e16` and DeepLabCut `3.0.0rc8`, matching
`uv.lock` and the installed packages. Relevant extractor files are
`pylidsPipeline/batch.py`, `preprocessing.py`, `extraction.py`, and `bundle.py`.
The upstream entry points are `pylids.pylids.analyze_video`,
`dlc_estimate_kpts`, `fit_eyelid`, `fit_pupil`, and
`deeplabcut.pose_estimation_pytorch.apis.videos.analyze_videos`.

For each participant, the wrapper prepares two eye videos and performs four
sequential passes: eyelid/eye0, eyelid/eye1, pupil/eye0, pupil/eye1. With multiple
participants, all eyelid passes precede all pupil passes. Preparing and hashing
each source is already shared between the two models. Eye0 is rotated once;
full-length eye1 passes through unchanged. Short tests clip both eyes and skip
whole-source hashing.

Each pass creates a new DLC runner and loads a checkpoint. DLC decodes and
preprocesses video frames, batches GPU/CPU inference, and writes HDF5
keypoints. Pylids reads that HDF5 even with `save_dlc_output=False`; the flag
means temporary storage, not in-memory inference. Pylids then fits geometry in
a serial Python loop, assembles a dictionary per frame, converts the complete
list to arrays, and writes an uncompressed NPZ. The extractor validates the
archive, computes QC, hashes outputs, and publishes the bundle.

Eyelid fitting includes two weighted polynomial fits and curve intersections
per successful frame. Pupil fitting estimates an ellipse and computes
residuals per frame. These stages use CPU code after neural inference. All
keypoints, predictions, frame dictionaries, and final arrays can coexist in
memory: inference is incrementally decoded, but the complete pipeline is not
bounded in memory independently of video length.

Both Pylids estimation flags being true does **not** fit both geometries for
each model. The model type gates the fitting branch. Disabling pupil
estimation during an eyelid pass would additionally introduce a `norm_pos`
field in this upstream version. Do not use that flag change as a shortcut.
The existing `--batch-size` reaches DLC through its `batchsize` compatibility
translation; the benchmark additionally verifies the actual runner batch.

## Optimization targets, in order

| Target | Evidence and expected benefit | First measurement |
| --- | --- | --- |
| CUDA compatibility and actual execution | The SIF installer loads checkpoints on CPU; that does not validate the node driver or a CUDA kernel. Pylids does not expose a device argument itself. | Same 60 frames on CPU and GPU, explicit DLC device, actual runner/model device recorded. |
| GPU batch size | Current default is 8. Larger batches may reduce launch overhead and improve utilization; CPU fitting time will remain. | 8, 16, 32 on the same 600 frames; GPU memory and array differences. |
| CPU thread limits | Torch, BLAS, OpenCV, and FFmpeg can otherwise compete for CPUs. Small fitting problems can suffer from large thread pools. | At the winning batch, compare 2, 4, 8 native threads only if the stage breakdown shows material CPU time. |
| Independent participant workers | The current wrapper serializes all inputs. Separate GPU workers can overlap inference and CPU fitting without frame stitching. | After the first screen, compare the same four participants sequentially on one GPU and concurrently on four separate GPUs. Start with one worker per GPU. |
| Local temporary storage | DLC always creates temporary HDF5 files; rotated/short clips and model config writes also need storage. | The launcher already puts these on job scratch. Measure source/output I/O separately if it remains material; avoid copying entire raw videos for a 60-frame test. |
| Model reuse | Four checkpoint loads per participant are confirmed by source; grouping model names in the outer loop does not preserve a runner. | Look at `model_loading` as a share of extraction; only implement persistent runners if extrapolated savings matter. |
| Geometry and output assembly | Serial fits and per-frame dictionaries may dominate once inference is fast. Whole-video memory grows with frame count. | If `geometry_assembly_and_npz` dominates, profile the fitting functions before attempting an upstream adapter or vectorization. |

AMP, compilation, new models, altered image resolution, skipped frames,
different fit thresholds, and multiple processes on the same GPU are later
experiments. They expand numerical or operational scope before the basic
bottleneck is known. Retain every frame, the current models, both geometries,
and the existing eye0 transform. The eye0 transform is a CRF-20 H.264 re-encode;
changing its codec, quality, or rotation path can change predictions.

An initial suspicion that bounded FFmpeg trims decoded the entire remaining
recording was checked locally and was not reproduced: a 12,000-frame synthetic
video, start 120, duration 60 stopped the filter input at frame 180 both with
and without an output frame limit. Decoded clip pixels were identical. No
preprocessing change was retained. Late test starts still require decoding
the prefix; use frame 0 for the first performance screen.

## First cluster jobs

Run from the repository root on Nyx. Set the two paths for your installation;
the image need not be rebuilt for these checkout-only benchmark additions.

```bash
export DATA_ROOT=/path/to/participant-root
export CONTAINER_IMAGE=/path/to/GLARE-pylids-extractor.sif

# Compatibility checks: 60 frames per eye, both models, batch 8, 8 threads.
sbatch benchmarks/run_benchmark.sh
DEVICE=cuda sbatch --partition=gpu --exclusive benchmarks/run_benchmark.sh
```

The GPU command follows the existing Py-Feat Nyx launcher: an exclusive GPU
node, without a GPU GRES request. Adapt the allocation options on clusters
with GRES. `GPU_ID` optionally selects a device; otherwise the first
scheduler-visible device is used, or GPU 0 when none is specified. The CPU
trial hides CUDA and explicitly requests a CPU runner. GPU failure is an
error, never a silent CPU fallback. Keep the SIF and source checkout fixed
throughout a comparison. The launcher stores the SIF SHA-256 and `nvidia-smi`
output; the trial records the actual PyTorch/CUDA versions.

If both compatibility checks pass, submit this small batch screen. All three
trials run on the **same node in one allocation**, in fresh processes, with
fresh clips, writable model caches, and export folders. The outer `sbatch`
options apply because the script is invoked by `bash` inside that allocation.

```bash
sbatch --job-name=pylids-batches --partition=gpu --exclusive \
  --nodes=1 --ntasks=1 --cpus-per-task=8 --time=01:00:00 \
  --output=slurm-%j.out --wrap='
    set -euo pipefail
    for batch in 8 16 32; do
      DEVICE=cuda BATCH_SIZE="$batch" FRAMES=600 \
        OUTPUT_FOLDER="$PWD/exports/batches-${SLURM_JOB_ID}-b${batch}" \
        bash benchmarks/run_benchmark.sh
    done
  '
```

Each output root contains `trial/summary.json` and the four standard bundles
under `trial/exports/<participant>/<eye>/<feature>/`. Scratch is removed at
job exit; exports and timing evidence are retained. `gpu.csv` samples GPU
utilization/memory once per second across all node GPUs. The CPU/GPU smoke
tests include substantial startup costs; do not extrapolate their speed ratio
to full recordings.

Supported launcher controls are `PARTICIPANT` (default `300`), `DEVICE`,
`GPU_ID`, `BATCH_SIZE`, `THREADS`, `FRAMES`, `START_FRAME`, `OUTPUT_FOLDER`, and
`CONTAINER_IMAGE`. The launcher refuses an existing output root. Python
arguments may also be appended, for example `--seed 20261022`. Native pool
limits are not CPU affinity. FFmpeg uses its own default thread selection;
preparation is measured separately rather than claiming it obeys `THREADS`.

## Reading and comparing results

`summary.json` includes the extractor commit/fingerprint and lock hash, seed,
source dimensions/counts, CPU affinity when available, effective devices and
batches, software versions, backend precision flags, per-bundle nested
timings, all QC reports, and a disjoint `stage_seconds` breakdown:

- `clip_preparation`: two clips prepared once each;
- `model_loading`: actual DLC runner construction and checkpoint loading;
- `video_decode_preprocessing_and_inference`: the DLC video loop, including
  decoding and transforms; this is not an isolated neural-network kernel time;
- `keypoint_io_and_setup`: keypoint time minus loading and video inference;
- `geometry_assembly_and_npz`: Pylids analysis minus keypoint extraction;
- `bundle_validation_and_publication`: wrapper time outside Pylids;
- `other_extraction`: discovery/provenance/orchestration remainder.

Do not add the nested `events` timings directly. `extraction_seconds` includes
fresh clip preparation and all four bundles. Imports/device preflight are
reported in `initialization_seconds`; SIF hashing/model-cache copying/container
startup are outside Python timing and visible in the Slurm log. Auditing after
extraction is also outside `extraction_seconds`. Peak RSS is for the Python
process over its lifetime, including imports; it excludes FFmpeg child memory.
PyTorch's allocated/reserved GPU peaks cover its allocator; GPU samples include
other GPU allocations and can miss brief peaks. Throughput counts both eyes'
frames once each, with both models included in the elapsed time.

Compare two completed trials on the cluster or after copying their output
roots locally. This operation does not import Pylids or load models:

```bash
uv run --locked python benchmarks/benchmark_pylids.py compare \
  --reference exports/batches-JOB-b8/trial \
  --candidate exports/batches-JOB-b16/trial \
  --output exports/comparison-b8-b16.json
```

The comparison checks bundle hashes, requested frame coverage, identical
sources/prepared video hashes, models, package versions, source provenance,
seed, and SIF identity when supplied. It reports numeric changes for every
NPZ field, including nested pupil ellipse fields, nonfinite-pattern changes,
and valid-fit counts. It reports differences without declaring an accuracy
tolerance or automatically accepting changed predictions. The benchmark's
explicit device/thread/seed controls live in its report, not the normal
bundle extraction configuration; retain the report with these exploratory
exports and use a separate output root for production.

## When to stop tuning and prepare production

1. Pick the fastest batch that fits comfortably in GPU memory and whose output
   differences have been reviewed. If batch 16 and 32 are close, prefer 16.
2. Repeat baseline and winner in alternating order, for example 8, 16, 8, 16
   inside one allocation with unique output roots. A practical initial gate is
   about 10% lower median extraction time, beyond repeat variation; this is a
   project stopping rule, not a statistical significance claim. Skip a thread
   sweep if its maximum possible benefit is already small.
3. If the first 600 frames are startup-dominated, use 2,000 frames for the two
   finalists. Check a later window and another participant before fixing
   numerical settings. Reuse the same source bounds within each comparison.
4. Test four independent participant workers only after the single-worker
   choice. Compare identical work on one versus four distinct GPUs, alternate
   phase order, verify numeric outputs, and record worker CPU/RAM/GPU peaks.
   This controller is a next step; it is deliberately not implemented before
   the first timings are available.
5. Run a longer segment or one complete participant to check RAM growth and
   full-run overhead. Short tests re-encode eye1, whereas full eye1 input passes
   through unchanged. Short-test rates therefore do not include full source
   hashing and cannot by themselves establish full-video cost or accuracy.
6. Freeze device, batch, thread, worker, model, and precision settings; add them
   to normal extraction provenance/reuse checks; add a production queue with
   isolated writable model caches, source consistency, safe resume, and one
   writer per participant. Document measured settings and limitations before
   tagging the final extractor release. No production settings are chosen by
   this investigation alone.

CUDA timings synchronize the process's device before and after measured
stages, following the [PyTorch CUDA timing guidance](https://docs.pytorch.org/docs/2.12/notes/cuda.html#asynchronous-execution).
The harness changes only device/thread/seed selection and wraps the pinned
API boundaries to time them. It leaves inference precision, geometry
algorithms, file formats, and the normal extraction API unchanged.
