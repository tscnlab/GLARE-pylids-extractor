# Pylids cluster optimization: investigation and first benchmarks

## Bright-light eyelid tracking review

`benchmarks/inspect_eyelids.py` compares actual original video pixels, all 32
saved eyelid landmarks, and the saved fitted curves in separate panels. It
does not rerun models, refit curves, alter confidence thresholds, or modify
production exports. This distinguishes coordinate-tracking errors from
polynomial fitting and downstream blink-detection decisions.
The current exploratory analysis computes aperture from confidence-supported
raw landmark pairs, not the saved polynomial curves. Curve repair alone would
not change that analysis's event detection. The report distinguishes crossing
within confident-point support from extrapolation outside it.

```bash
export RAW_RECORDING=/path/to/raw-pupillometry/300/000
.venv/bin/python benchmarks/inspect_eyelids.py \
  --recording "$RAW_RECORDING" \
  --bundles exports/pilot-1147073/trial/exports/300 \
  --events /path/to/timing/trial_events.csv \
  --calibration /path/to/calibration/light_source_spectral_measurements.csv \
  --participant 300 --eyes eye1 eye0 \
  --output exports/pilot-1147073/eyelid-bright-review-20261028
```

Use a new output directory. The recording must have the original eye videos,
`eye*_timestamps.npy`, and `info.player.json`. Local byte-identical copies are
supported; video hashes must match the full-length extraction manifests. The
script also checks NPZ/QC hashes and archive CRCs, and requires one saved row
per original video/timestamp frame. Legacy exports without manifests are not
accepted by this diagnostic.

The maximum photopic condition is identified from the six-condition source
calibration, rather than assumed from its numeric label. Its first, middle
and last occurrences are reviewed, plus the first lowest-light control. For
participant 300 these are brightest-condition trials 1, 13 and 35, and dark
trial 2. Condition 5 is approximately 9,822 photopic lux / 8,408 melanopic EDI
lux in the supplied calibration; these are condition labels, not an estimate
of instantaneous retinal exposure or IR camera brightness.

Fixed snapshots default to -1, +1, +18 and +31 seconds relative to the pupil
lights-on marker. Additional examples target the smallest supported paired
landmark gap and the largest supported landmark step in the programmed
3–33-second plateau. Narrow-gap contexts cover -150, -75, 0, +75 and +150 ms
using actual recorded timestamps. Sampling is deterministic and deliberately
diagnostic, so it cannot estimate population tracking accuracy or blink rates.

All video access is sequential: no random seeking or fixed-FPS conversion.
Eye0 is rotated according to its original analysis manifest. Displaying the
rotated raw source does not reproduce compression in its prepared inference
video; eye1's full inference input was the unchanged raw source. Keep eye0
separate because the user reported moving its camera during the recording.

Filled landmarks exceed the pinned **eyelid** fitting cutoff of 0.2; hollow
points are still shown. This is unrelated to the pupil ellipse cutoff of 0.3.
The reported paired-gap proxy requires three confidence-supported, nonnegative pairs and follows the
exploratory eye-event analysis; it is not a manual closure label. Finite saved
curves and confidence scores do not establish anatomical correctness.

`index.html` contains grouped contact sheets, exact frame/time identifiers,
whole-plateau availability summaries, and links to `samples.csv` and
`review.json`. The latter records input/artifact hashes, timing/selection
parameters, extraction provenance and the diagnostic's source hash. Optional
`--annotations review-notes.json` embeds documented qualitative review notes;
these are not independent human ground-truth contours. Video frames and the
resulting gallery are private participant data and remain in ignored exports.

## Benchmark status

Status: short-run tests and one full-length participant pilot passed execution audits.
The rebuilt CUDA 12.6 image resolves the original driver incompatibility.
GPU extraction was 2.34 times faster in the 60-frame smoke test. Batch 8 was
fastest in the 600-frame screen and repeated 2,000-frame tests. Four workers
on four GPUs achieved 3.94× scaling on identical short segments. Retain
batch 8 and eight native threads per worker. The full pilot used 19.1 GiB
Python RAM and exposed substantially lower pupil-fit coverage than the short
tests. The node's reported 250-GiB allocation capacity can accommodate four
32-GiB worker budgets; full-length concurrency and measurement QC must be resolved before
declaring four full-length workers production-ready. The timestamp and
Py-Feat repositories provide the pattern: compatibility check, small screen,
repeat the winner, then test independent participant workers. Their winning
settings are not evidence for Pylids.

The [production launcher](production.md) now implements the participant queue,
verified bundle reuse, explicit CUDA/thread/seed policy and per-attempt logs.
Production smoke job 1147235 passed the four-worker, 2,000-frame execution
audit; four-worker full-length concurrency validation is still pending.
The selected pupil cutoff is now 0.3;
historical benchmark results below retain their original 0.4 policy.

## Full-length results: job 1147073

Participant 300 completed both models on both complete eye videos on gpu-1,
batch 8, eight native threads, seed `20261022`, source commit
`3455328406e30254b44e5b6d38f8a3efd8a6f6cb`, lockfile SHA-256
`c6c78869cb0f527bfeb432c7bd84e60a2e29247e50f9a3d9582e4e75d9a2d2ce`,
and SIF SHA-256
`51b8084f1dccba32f8a6be8343a51ba478cdb93b353b277ff892981e9c63dd76`.
All four runners verified CUDA device 0 and batch 8. No clipping bounds were
set. Eye0 covered all 379,123 source frames and eye1 all 356,579, for 735,702
eye frames with both models included in the elapsed time.

| Measurement | Full-length participant 300 |
| --- | ---: |
| Extraction wall time | 13,715.55 s (3 h 48 min 36 s) |
| Timed `srun` wall time | 3 h 48 min 56 s |
| Throughput, both models included | 53.640 eye frames/s |
| Peak Python RSS | 19.109 GiB |
| PyTorch peak allocated/reserved GPU memory | 227.1 / 354 MiB |
| Sampled total GPU memory peak | 495 MiB |
| Sampled GPU 0 mean utilization | 43.01% |
| Total NPZ output size | 2.111 GiB |

The local audit rechecked NPZ/QC SHA-256 hashes, ZIP archive CRCs, frame
coverage, and recomputed QC from every saved array. All four recomputed QC
reports exactly matched the saved JSON. Both feature manifests for each eye
recorded the same full-file source SHA-256: eye0
`269bfa04694c66a5e71f09fb9b0b01253e9a33df763b1785c93b6a2f8a46377c`
and eye1
`67039b5bfe65f7d6b4aac3e3fd5319865bcfd61774c96ca30fdaa24c16d83cf5`.
Eye0's prepared input had a different hash with rotation enabled; eye1's
analysis hash equalled its raw source hash with rotation disabled. This
confirms the expected recorded full-input paths and unchanged eye1 input.

Video decoding/preprocessing/inference accounted for 86.45% of extraction
(11,856.95 s), geometry/assembly/NPZ 8.85% (1,214.20 s), and keypoint setup/I/O
2.95% (404.17 s). Full eye0 preparation took 195.99 s (1.43%); output
validation/publication took 27.66 s (0.20%). Model loading was only 1.40 s
(0.01%). Further checkpoint-loading optimization is not a meaningful target
for these full recordings. Python used about 2.77 CPU cores on average over
extraction; eight threads remains the tested setting.

**Host RAM changes the production plan.** The full-video 19.109-GiB Python
peak is far above the 1.57-GiB short-run peak, while GPU memory stayed the
same. Four comparable concurrent workers could require approximately
76.44 GiB for Python alone, before FFmpeg, container/job overhead, and
headroom for other participants. The pilot's 32-GiB worker budget succeeded;
it is a reasonable initial budget for comparable recordings, not a validated
bound for the cohort. Four such budgets total 128 GiB and must fit the node's
actual allocatable memory. The copied results contain neither Slurm MaxRSS
accounting nor the node's host-RAM inventory. Check these before selecting
four versus fewer full-video workers:

```bash
sacct -j 1147073 --format=JobID,State,Elapsed,MaxRSS,ReqMem,ExitCode
scontrol show node gpu-1
```

The report records a process-lifetime RSS peak, not a memory time series or
the exact stage responsible. Four-worker full-length scaling and aggregate
host memory have not yet been measured. Nearly linear scaling on 2,000 frames
does not resolve this capacity requirement.

**Measurement coverage also needs review.** Every source frame is retained;
invalid geometry is not a missing export row. The saved structural/QC status
is `pass`, but that label does not mean all measurements are usable:

| Model/eye | Valid fits | Invalid fits | Valid-fit coverage | Mean DLC confidence |
| --- | ---: | ---: | ---: | ---: |
| Eyelid eye0 | 339,032 | 40,091 | 89.43% | 0.3563 |
| Eyelid eye1 | 343,286 | 13,293 | 96.27% | 0.3391 |
| Pupil eye0 | 208,058 | 171,065 | 54.88% | 0.2830 |
| Pupil eye1 | 155,449 | 201,130 | 43.59% | 0.2470 |

Mean frame confidence was below the wrapper's 0.5 low-confidence threshold on
82.35%/92.31% of eyelid frames and 85.96%/89.24% of pupil frames (eye0/eye1).
Participant 300 again emitted poorly conditioned polynomial-fit warnings.
Structurally valid geometry and confidence are not independent accuracy
validation. Keep invalid-fit masks explicit in downstream analysis.

The pupil coverage decline is visible within the full recordings themselves.
In ten equal frame-count windows, valid-fit coverage fell from 90.06% to
37.93% for eye0 and 78.55% to 26.21% for eye1 between the first and last
windows. It varies between windows rather than declining monotonically.
These values do not identify the cause; inspect representative early,
middle, and late source frames before changing models or thresholds. Short
tests were not representative of full-recording coverage. Short eye1 tests
also re-encode the video whereas the full run passes the original through,
so their numerical outputs are not a controlled same-input comparison.

The window report is `exports/pilot-1147073/pupil-qc-windows.json` and can be
reproduced from the saved NPZs with:

```bash
uv run --locked python - <<'PY'
import json
from pathlib import Path
import numpy as np
from benchmarks.benchmark_pylids import fitValidity

root = Path("exports/pilot-1147073")
report = {}
for eye in ("eye0", "eye1"):
    with np.load(root / "trial/exports/300" / eye / "pupil/dlc_annotation.npz",
                 allow_pickle=True) as archive:
        data = {key: archive[key] for key in
                ("ellipse", "diameter", "norm_pos", "dlc_confidence")}
    count = len(data["diameter"])
    valid = fitValidity(data, "pupil", count)
    edges = np.linspace(0, count, 11, dtype=int)
    report[eye] = {
        "first_2000_valid_count": int(valid[:2000].sum()),
        "windows": [
            {"start_frame": int(start), "stop_frame_exclusive": int(stop),
             "valid_fit_percent": float(100 * valid[start:stop].mean()),
             "mean_keypoint_confidence": float(np.mean(data["dlc_confidence"][start:stop]))}
            for start, stop in zip(edges[:-1], edges[1:])
        ],
    }
(root / "pupil-qc-windows.json").write_text(json.dumps(report, indent=2) + "\n")
PY
```

Conclusion: full-length execution and provenance passed for participant 300.
Keep CUDA 12.6, batch 8, and eight threads; no image rebuild or further batch
screen is indicated. Before cohort production, establish a node-compatible
worker/memory budget, review full-recording measurement coverage, then add
the production queue/resume and fixed device/thread/worker provenance. Raw
evidence is under `exports/pilot-1147073/` and `exports/slurm-1147073.out`.

### Node capacity and pupil-fit investigation

The subsequent `scontrol show node gpu-1` output supplied on 2026-10-26
reports 32 CPUs and `CfgTRES` memory of 250 GiB (`RealMemory=256000`). Four
eight-thread workers with 32-GiB budgets therefore fit the reported node
capacity. This resolves capacity planning, but does not measure aggregate
full-length memory or guarantee the same bound for longer recordings.
`sacct` could not reach the accounting database; that connectivity failure
does not invalidate the completed extraction or provide a Slurm MaxRSS value.

Participant 300's eye0 camera was moved mid-trial, according to the user.
Investigate eye1 first as the control, retaining eye0 as a separate camera
placement issue. The pinned `pylids.fit_pupil` requires **at least six of
16 keypoints with confidence strictly greater than 0.4**. In the full saved
outputs, every pupil frame without positive geometry had fewer than six
such points: 171,065 eye0 frames and 201,130 eye1 frames. There were zero
eligible frames without positive geometry in either eye. This identifies
the immediate rejection mechanism, without establishing whether excluded
keypoints were accurate or the pupil was visible.

Positive geometry alone also permits implausible measurements. Eye1 has five
saved ellipses with an axis longer than the 320-pixel image width and eleven
with a centre outside the image. Its median positive diameter is 55.56 pixels,
but its maximum is 3,111.65 pixels. These are diagnostic flags, not validated
acceptance criteria. Lowering the confidence cutoff must not be justified by
coverage alone: at cutoffs 0.3 and 0.2, 186,464 and 208,000 eye1 frames would
have six eligible points, respectively, but these counts do not measure
accurate fits or even successful refits.

Generate a local visual review from the saved full-length eye1 pupil bundle
and the exact original video; no cluster job or model inference is needed:

```bash
export RAW_ROOT=/path/to/raw-pupillometry
uv run --locked python benchmarks/inspect_pupil.py \
  --video "$RAW_ROOT/300/000/eye1.mp4" \
  --bundle exports/pilot-1147073/trial/exports/300/eye1/pupil \
  --output exports/pilot-1147073/eye1-review-20261027 \
  --seed 20261022 --cutoff 0.4 --bins 10 \
  --context-frames 120 --playback-fps 30
```

The output directory must be new or empty. The script verifies the complete source
and NPZ SHA-256 hashes against the extraction manifest, rejects rotated or
clipped inputs, and sequentially decodes frames to avoid random-seek alignment
ambiguity. Each of ten temporal bins contributes up to five stratified random
examples (accepted with >=8 or 6-7 confident points; rejected with 4-5, 3, or
0-2), plus the largest positive diameter in that bin. Empty strata are not
silently replaced. The deliberately stratified sample does not estimate
prevalence or accuracy.

`index.html` links contact sheets, raw/overlay frame pairs, six context clips,
and context filmstrips. Green rings mark points above the cutoff, pink crosses
mark excluded points, and yellow outlines show saved ellipses. Clips cover up
to 120 source frames either side of each centre, played at 30 fps for slow
motion; frame indices, rather than playback time, identify the source rows.
`samples.csv` and `review.json` record sampling parameters, frame indices,
decoder-reported source times, input identities, package versions, extraction
provenance, and artifact hashes. Review images/videos stay in ignored
`exports/`; they are not committed. No extraction thresholds or production
geometry are changed by this diagnostic.

### Completed eye1 visual review: 2026-10-27

After reconnecting the raw-data volume, the review completed in
`exports/pilot-1147073/eye1-review-20261027/`. Open `index.html` for five contact
sheets covering all 60 sampled frames, six context clips, and their filmstrips.
The original video was temporarily copied to local disk to avoid repeated
network reads, then its full SHA-256 was verified against the original extraction
manifest before decoding. The temporary complete copy was removed automatically.
The 79 generated artifacts passed hash checks; all six clips contain exactly
241 source frames at the requested 30-fps inspection playback rate. The audit
is recorded in `exports/pilot-1147073/eye1-review-audit.json`.

The source is MJPEG with irregular presentation timestamps: 356,579 frames over
3,259.031189 seconds, averaging approximately 109.413 fps. The container time
base is 1/65535; its reported `r_frame_rate=65535/1` is not a physical camera
capture rate. Do not convert frame indices to seconds using a fixed 120 fps.
Random OpenCV frame seeking produced different images from sequential decoding
in all 18 checked early examples, despite reporting the requested frame index.
The final review uses sequential decoding; all 18 sequential prefix images
matched its final PNGs exactly. Discard the separate experimental directory
`eye1-unreliable-random-seek-preview/` for scientific interpretation. Source
stream metadata and the comparison are saved in `eye1-video-stream.json` and
`pupil-seek-check.json` under the pilot directory. The regression test now
checks sampled-frame and clip alignment on a video with irregular timestamps.

Visual inspection of the 60-frame sample and all six context filmstrips shows
three distinct situations:

| Situation | Example source frames | Interpretation |
| --- | --- | --- |
| Clear pupil with a reasonable saved outline | 4,844; 43,047; 159,964; 348,839 | Good fits still occur late in the recording. The sampled eye1 views do not show a sustained loss of camera framing. |
| Closed or heavily occluded eye without a fit | 23,668; 42,483; 119,154; 213,420; 289,674 | A missing pupil measurement is appropriate here; increasing fit coverage is not itself a quality improvement. |
| Visible pupil rejected by the confidence gate | 25,048; 143,081; 165,373 | Some discarded points appear near the visible pupil boundary. These are candidates for a controlled offline refit, not proof that a lower cutoff is accurate. |
| Accepted ellipse extrapolated from a limited keypoint arc | 31,078; 64,633; 108,349; 149,190; 349,007 | Six or seven confident points can still produce a very poor ellipse. Positive axes and a finite centre do not establish measurement validity. |

Around frame 64,633, the saved diameter is **3,111.65 pixels**, compared with
54.07 at frame 64,513 and 55.32 at frame 64,693. The pupil remains visible
while the fit changes drastically; the accepted points at the outlier lie
mostly on a small lower arc. The filmstrip is `context-064633.png`. Other
contexts show failures through eyelid closure and after reopening, followed by
good fits again. This supports both genuine visibility-related gaps and
confidence/geometry failures; it does not reduce the problem to camera motion
or a single overly strict cutoff.

Across the complete saved eye1 output, 46.71% of frames have only zero to two
keypoints above 0.4, 9.70% have three to five, and 43.59% have six or more.
These are confidence counts, not percentages of closed eyes or accurate
measurements. The visual sample is deliberately stratified and includes each
bin's worst diameter; do not infer cohort error rates, blink prevalence, or
accuracy from its category proportions. No manual reference contours or
quantitative accuracy scores have yet been established.

**Next step:** retain the extraction settings and the production cutoff of
0.4 while running a small offline comparison of 0.4, 0.3 and 0.2 on the saved
keypoints. Use the reviewed frames, manually checked pupil boundaries for the
visible-pupil cases, and closed-eye negative controls. Check centre/diameter
accuracy, newly accepted bad fits, and unstable geometry rather than just
counting nonzero fits. No GPU inference or image rebuild is needed for that
experiment. Assess geometry/occlusion quality flags alongside the cutoff;
simple image-bound checks will catch the most extreme outliers but cannot
validate every plausible-sized ellipse. Preserve every raw row and report
quality masks separately. Validate the selected measurement policy on another
participant before cohort production. CUDA 12.6, batch 8, and eight threads
remain the tested performance settings.

### Offline pupil-cutoff comparison: 2026-10-27

Eyelid extraction is the user's production priority. This small pupil experiment
reuses the completed eye1 review and does not alter eyelid settings or any
production fitter. It compares **per-keypoint ellipse-fitting cutoffs**, not a
threshold applied to the exported mean frame confidence. The original confidence
scores are unchanged.

`benchmarks/refit_pupil.py` replays the pinned Pylids default least-squares
`EllipseModel` path with six required points, strict `confidence > cutoff`,
and RANSAC disabled. It verifies the NPZ and every lossless raw review image,
then requires the 0.4 replay to reproduce the saved geometry before comparing
0.3 and 0.2 on exactly the same 60 frames. The largest absolute baseline-field
difference was `2.13163e-11`. No GPU, model inference, video seeking, resampling,
or changes to the original export bundles were involved.

The comparison gallery is
`exports/pilot-1147073/eye1-pupil-cutoffs/index.html`. Each row shows raw pixels,
0.4, 0.3 and 0.2 at the same scale. It highlights six visible-boundary reference
frames, with expandable closed-eye controls and all ten comparison sheets.
`comparison.csv` contains the per-frame geometry and reference measurements;
`comparison.json` records settings, versions, hashes, baseline parity and
annotations.

| Cutoff | Positive fits in the fixed sample | Six visible reference cases fitted | Seven closed-eye controls fitted | Largest sample diameter |
| --- | ---: | ---: | ---: | ---: |
| 0.4 | 30 / 60 | 3 / 6 | 0 / 7 | 3,111.65 px |
| 0.3 | 45 / 60 | 6 / 6 | 0 / 7 | 71.98 px |
| 0.2 | 52 / 60 | 6 / 6 | 0 / 7 | 76.17 px |

All ten baseline frames selected as their bin's largest pupil diameter had
diameters above 100 pixels at 0.4; none exceeded 100 at either lower cutoff.
This is a descriptive check on deliberately selected extremes, not a proposed
100-pixel production rejection rule or a recording-wide outlier rate. At frame
64,633, the 3,111.65-pixel fit becomes 49.72 at 0.3 and 48.96 at 0.2, with
visually much more plausible outlines. Frames 25,048, 143,081 and 165,373 gain
fits at both lower cutoffs while the seven fully closed controls remain
unfitted.

**0.3 is the preferred next-pilot candidate.** The additional seven fits at
0.2 include questionable measurements during partial closure: frame 440 gains
a 76.17-pixel ellipse extending into the eyelid, while frame 352,955 gains a
16.93-pixel ellipse on a small interior region. Some 0.3 additions also remain
wrong, such as the 19.72-pixel fit at frame 55,061. Lowering the cutoff improves
some misses and weakly constrained ellipses; it does not eliminate model errors
or make measurements during occlusion dependable. There are also individual
cases where 0.2 looks better than 0.3, so the recommendation is provisional.

The versioned input `benchmarks/references/pilot-1147073-eye1.json` contains
approximate visual annotations made by the assistant from enlarged raw pixels,
before viewing the three-cutoff comparisons. These are exploratory references,
**not independent human ground truth**. Frames 4,844, 159,964 and 348,839 have
approximate full contours; the other three visible cases have only lateral and
lower visible arcs, for which full-centre/diameter errors are not reported.
Estimated boundary placement uncertainty is approximately three pixels. On the
three shared full-reference cases, median visible-boundary errors are 1.18,
1.14 and 1.14 pixels at 0.4/0.3/0.2. Differences this small do not establish an
accuracy advantage. Reference-fit counts differ across cutoffs; do not compare
an aggregate over three surviving references with an aggregate over all six
as though they were matched accuracy scores.

The complete eye1 recording has 155,449 / 186,464 / 208,000 frames with six
eligible keypoints at 0.4 / 0.3 / 0.2, respectively. The latter two are
**eligibility counts**, not a full-recording refit or accuracy result. The
sample's baseline stratification and selected extremes also prevent its
30/45/52 fit counts from estimating recording-wide performance.

Reproduce the comparison using the existing verified review (choose a new or
empty output directory):

```bash
.venv/bin/python benchmarks/refit_pupil.py \
  --bundle exports/pilot-1147073/trial/exports/300/eye1/pupil \
  --review exports/pilot-1147073/eye1-review-20261027 \
  --annotations benchmarks/references/pilot-1147073-eye1.json \
  --cutoffs 0.4 0.3 0.2 \
  --output exports/pilot-1147073/eye1-pupil-cutoffs
```

The local macOS SciPy 1.15.3 wheel targeting macOS 14 failed to import because
of the [upstream Mach-O/PROPACK issue](https://github.com/scipy/scipy/issues/25635).
Installing the macOS 12 ARM wheel of **the same locked SciPy version** restored
imports and passed the baseline replay check. The Linux image and dependency
versions were unchanged. The alternate wheel and its SHA-256 are already in
`uv.lock`; its distribution metadata is recorded in `comparison.json`. On an
affected Mac, apply this after the normal locked environment sync and run the
script directly, without a subsequent sync replacing the local wheel:

```bash
uv pip install --python .venv/bin/python --no-deps --reinstall \
  'https://files.pythonhosted.org/packages/a0/6e/0c3bf90fae0e910c274db43304ebe25a6b391327f3f10b5dcc638c090795/scipy-1.15.3-cp310-cp310-macosx_12_0_arm64.whl#sha256=ad3432cb0f9ed87477a8d97f03b763fd1d57709f1bbde3c9369b1dff5503b253'
```

Following review, the user selected **0.3 as the production pupil fitting
default**. `extract_pylids.py --pupil-keypoint-cutoff` exposes the setting, and
every new pupil manifest records the effective policy. Eyelid fitting is
unchanged. Continue production preparation with eyelids as the priority and
CUDA 12.6 / batch 8 / eight native threads as the tested performance settings.
The comparison above remains evidence from one deliberately selected sample,
not a recording-wide accuracy claim.

### Applying another cutoff to complete archived exports

`refit_pupil.py` at the repository root processes complete pupil bundles or an
entire exported cohort using their saved keypoints. It shares the tested
default-path fitter with `benchmarks/refit_pupil.py`; the latter remains a
60-frame comparison tool. Both preserve the original neural predictions.

```bash
uv run --locked python refit_pupil.py \
  --input-folder /path/to/original_exports \
  --output-folder /path/to/derived_exports_cutoff_04 \
  --pupil-keypoint-cutoff 0.4
```

The output root must be new and disjoint from the input. Derived bundles
preserve every array and row except for recomputed ellipse/diameter/normalized
centre, retain failed fits, and recompute QC. A manifest marked `pupil_refit`
records the new geometry policy, fitting software, current extractor source,
parent hashes and complete parent inference manifest. It is kept distinct from
a fresh model extraction. Original bundles are not overwritten; retain them
for sensitivity analyses and audit. This also supports reanalysing a 0.3
dataset at 0.2 or 0.4 later, since no confidence-filtered predictions are dropped.
No original video, model download, or GPU is needed.

## Full-length pilot: one complete participant

Start with one complete participant before multiplying the unmeasured
whole-video RAM footprint across four workers. The single-worker benchmark
supports `FRAMES=0`: each eye runs to its own end, both models run at batch 8,
raw sources are hashed once each, eye0 is fully rotated, and full eye1 input
passes through unchanged. This exercises the normal full-extraction path;
it does not clip both eyes to a common frame count. `START_FRAME` must be 0.

After pushing this checkout and pulling it on Nyx, launch from the repository
root using the existing rebuilt image:

```bash
export DATA_ROOT=/path/to/participant-root
export CONTAINER_IMAGE="$PWD/GLARE-pylids-extractor-cu126.sif"
DEVICE=cuda PARTICIPANT=300 FRAMES=0 BATCH_SIZE=8 THREADS=8 \
  sbatch --job-name=pylids-full-pilot --partition=gpu --exclusive \
    --cpus-per-task=8 --mem=32G --time=12:00:00 benchmarks/run_benchmark.sh
```

No image rebuild is needed. The pilot requests one GPU worker with eight
native threads, 32 GiB host memory, and a twelve-hour limit. Nyx's exclusive
node policy still reserves the GPU node. The time/memory requests are pilot
budgets, not measured full-run requirements. Do not modify the checkout or
raw data while the job is running.

Results default to `exports/pilot-<job-id>/`, including the SIF hash, GPU
samples, and `trial/summary.json` plus four NPZ/QC/manifest bundles under
`trial/exports/300/`. The summary records `frames: null` for full mode and
actual per-eye source lengths. The audit requires complete source hashes
and each bundle's frame count to match that eye's source metadata. A failed
coverage check is an error to investigate, not permission to truncate rows.

Inspect the Slurm log and trial summary after completion. We need peak Python
RSS, phase durations, actual per-eye frame coverage, full-file source hashes,
and QC/fit failures. Python peak RSS excludes FFmpeg child memory; also retain
Slurm's accounting information for the job:

```bash
sacct -j JOB_ID --format=JobID,State,Elapsed,MaxRSS,ReqMem,ExitCode
```

After a successful full pilot, choose a full-worker memory budget with
headroom and validate it against node RAM before preparing the four-worker
production queue/resume. The short-run 1.57-GiB worker peak is not a suitable
full-run memory estimate.

## Participant scaling results: job 1147070

The first 2,000 frames per eye of participants 300–303 were processed with
both models, batch 8, eight native threads per worker, and seed `20261022`.
Both phases ran on gpu-1 with source commit
`dd562ffe4fe2c564fe69e1a78e2717779f9bbb30`, lockfile SHA-256
`c6c78869cb0f527bfeb432c7bd84e60a2e29247e50f9a3d9582e4e75d9a2d2ce`,
and SIF SHA-256
`51b8084f1dccba32f8a6be8343a51ba478cdb93b353b277ff892981e9c63dd76`.
Sequential work used GPU 0; concurrent participants used four distinct
Quadro RTX 5000 GPU UUIDs, each with one worker. All CUDA kernel checks and
all 32 model runner device/batch checks passed.

| Same work: four participants, both eyes/models | One GPU, sequential | Four GPUs, concurrent |
| --- | ---: | ---: |
| Phase wall time | 412.189 s | 104.510 s |
| Eye frames/s, both models included | 38.817 | 153.095 |
| Throughput speedup | Baseline | 3.944× |
| Efficiency relative to ideal four-GPU scaling | Baseline | 98.60% |

Per-participant extraction times were 82.60, 85.20, 87.14, and 85.64 seconds
sequentially, versus 83.45, 86.05, 87.13, and 86.56 seconds concurrently.
The largest slowdown for an individual participant was 1.08%, supporting
little observed interference at four workers for this workload. This phase
measurement includes startup and short-clip preparation, as defined below.
The common preflight/model-cache copies are excluded. This is one phase pair
with sequential work first, not a repeated or order-balanced experiment.

Python peak RSS was 1.56–1.57 GiB per worker. Every worker recorded 227.1 MiB
peak allocated and 354 MiB peak reserved in the PyTorch GPU allocator;
one-second device samples peaked at 495 MiB total memory on each active GPU.
Sampled GPU utilization averaged 31.25% on GPU 0 in the sequential phase and
30.16–30.88% per GPU in the parallel phase, including imports and CPU stages.
Average Python-process CPU use during extraction was about 2.65 cores per
concurrent worker; eight remains the tested thread budget, not a claim that
all eight cores are continuously busy. These short-run measurements do not
establish full-video host-memory requirements. Neither nearly linear scaling
nor these utilization averages establish maximum possible GPU throughput.

The complete report was independently regenerated locally with
`collectResults`; it exactly matched the recorded report except for the new
completion timestamp. This rechecked hashes, source/plan consistency,
physical GPU assignments, frame coverage, recomputed QC, and numeric arrays
for all 32 bundles (16 matched eye/model pairs). There were **zero changed
fit-validity frames and zero changed nonfinite patterns**. Each phase had
31,217 valid model-frame fits out of 32,000, with the same failed frames.

Numeric values were not exactly identical. Maximum raw keypoint-coordinate
difference was 0.00003052 pixels. Maximum fitted eyelid-coordinate difference
was 0.014367 pixels; maximum pupil-diameter difference was 0.018526 pixels,
pupil-center difference 0.014800 pixels, and full ellipse-axis difference
0.030036 pixels. No eyelid-coordinate or pupil-diameter change exceeded
0.1 pixels. The 99th-percentile absolute upper-eyelid coordinate difference
was 0.0001121 pixels; 73 of 16,000 pupil-diameter values differed at all.
This is strong agreement on these segments, not a measurement-accuracy
validation or a promise of bitwise reproducibility. Participant 300 emitted
poorly conditioned polynomial-fit warnings in both phases; these are not
unique to concurrent execution.

Reproduce the audit after copying the full result folder:

```bash
uv run --locked python benchmarks/benchmark_parallel.py report \
  --output-folder exports/scaling-1147070
```

**Conclusion:** use four independent participant workers, one GPU each,
batch 8, and eight native threads per worker (32 CPUs total) as the candidate
production configuration. Additional small batch screens are not warranted
by the current evidence. The next main validation is a full-length pilot to
check RAM growth, complete source hashing, full eye0 rotation, unchanged
full-video eye1 input, and output/storage costs. Source lengths here are
342,846–379,123 frames per eye, so the 2,000-frame test covers only about
0.5–0.6% of each recording. Do not extrapolate the 1.57-GiB host-memory peak
as a full-video requirement.

A reversed phase-order repeat can check residual cache/order effects if
needed. More workers per GPU might improve utilization, but remain untested
and multiply the unverified full-video RAM footprint; retain one per GPU
until the long pilot is understood. Once the pilot is satisfactory, freeze
device/thread/batch/worker settings in normal extraction provenance and add
the production queue, isolated caches, source consistency and safe resume.
Raw evidence remains in `exports/scaling-1147070/` and
`exports/slurm-1147070.out`, ignored by Git.

## Batch confirmation: job 1146612

All four 2,000-frame trials passed on gpu-1 with the same image/source as
job 1146611, eight native threads, and seed `20261022`. All 16 bundles passed
hash, archive, and coverage checks; recomputed QC matched saved QC exactly.

| Trial | Batch | Extraction time |
| ---: | ---: | ---: |
| 1 | 32 | 88.9194 s |
| 2 | 8 | 83.1560 s |
| 3 | 32 | 88.9193 s |
| 4 | 8 | 82.7174 s |

Median extraction time was 82.9367 s for batch 8 and 88.9193 s for batch 32:
**6.73% less elapsed time** at batch 8. Batch 8's repeats differed by 0.53%
of their median. Allocated/reserved GPU peaks remained 227.1/354 MiB at
batch 8 versus 1,320.7/2,870 MiB at batch 32. This confirms the practical
choice to retain batch 8; stop batch tuning at this point.

Fit-validity masks were identical across all four runs. Valid-fit counts
were 2,000 for eye0 eyelid, 1,997 for eye1 eyelid, 1,794 for eye0 pupil, and
1,724 for eye1 pupil. Batch 32 repeats were exactly equal numerically.
Batch 8 repeats were not exactly equal, but maximum fitted eyelid-coordinate
and pupil-diameter differences were 0.001667 pixels and 0.00000842 pixels.
Do not promise bit-for-bit repeatability for the current GPU configuration.

Between batch 32 and batch 8, most coordinate differences were small, but
eyelid polynomial fitting amplified differences in a few frames. Eye1's upper
curve differed by up to 5.6433 pixels, with three frames exceeding 1 pixel;
eye0's lower curve differed by up to 2.8065 pixels in one frame. Eye1's upper
curve had a 99th-percentile absolute coordinate difference of 0.00222 pixels.
Pupil diameter differed by up to 0.02560 pixels. These are not grounds to
claim that batch sizes are numerically interchangeable or that either is
more accurate. They reinforce keeping one batch size fixed across exports.

Reproduce the repeat and cross-batch comparisons:

```bash
uv run --locked python benchmarks/benchmark_pylids.py compare \
  --reference exports/confirm-1146612-r1-b32/trial \
  --candidate exports/confirm-1146612-r3-b32/trial \
  --output exports/comparison-1146612-repeat-b32.json
uv run --locked python benchmarks/benchmark_pylids.py compare \
  --reference exports/confirm-1146612-r2-b8/trial \
  --candidate exports/confirm-1146612-r4-b8/trial \
  --output exports/comparison-1146612-repeat-b8.json
uv run --locked python benchmarks/benchmark_pylids.py compare \
  --reference exports/confirm-1146612-r1-b32/trial \
  --candidate exports/confirm-1146612-r2-b8/trial \
  --output exports/comparison-1146612-b32-b8.json
```

## Reproducing the one-versus-four participant benchmark

`benchmarks/run_parallel.sh` processes the same four participants in two
phases: sequentially on one GPU, then concurrently on four distinct GPUs.
Defaults are participants 300–303, first 2,000 frames per eye, both models,
batch 8, eight native threads per worker, seed `20261022`, one exclusive Nyx
GPU node, 32 CPUs, and one hour. These settings were validated for the short
segments in job 1147070; full-length production behaviour remains untested.

After updating the cluster checkout, launch from its repository root:

```bash
export DATA_ROOT=/path/to/participant-root
export CONTAINER_IMAGE="$PWD/GLARE-pylids-extractor-cu126.sif"
sbatch benchmarks/run_parallel.sh
```

No image rebuild is needed. All four participants must have both eye videos
and enough frames. Override IDs with `PARTICIPANTS="300 305 312 314"`. By
default the launcher uses the scheduler's four visible devices, or GPUs
0–3 when none are specified; `GPU_IDS="0 1 2 3"` can select them explicitly.
`PHASE_ORDER=parallel-first` reverses the two phases for a later order check.
`FRAMES`, `START_FRAME`, `THREADS`, `BATCH_SIZE`, `SEED`, and `OUTPUT_FOLDER`
are also explicit launcher controls. Keep batch 8 for this scaling test.

The preflight exercises a real kernel on all four visible devices, records
distinct physical GPU UUIDs, checks every input pair, and captures image and
source identity. Every worker uses a fresh interpreter and container with
its own writable model cache at `/opt/pylids-config`, its own TMPDIR and
clip cache, and a separate export directory. The launcher uses exact,
exclusive eight-CPU Slurm steps so four workers can run at the same time.
Native pool limits are not a CPU-affinity guarantee; FFmpeg retains its
default thread selection. Source fingerprint checks reject checkout changes
before/during each trial. Keep the checkout, SIF, and raw data fixed.

The SIF is hashed once and all eight model-cache copies are prepared before
timing either phase. Phase wall time includes worker/container startup,
Python imports, fresh clip preparation, extraction, and each worker's final
audit/report. It excludes the common preflight, initial model-cache copies,
and cross-phase comparison. All participants are therefore timed for the
same work in both phases. Wall intervals use the same node's epoch clock.

Results are under `exports/scaling-<job-id>/`:

- `plan.json`: inputs, settings, source/image identity, phase order, GPU UUIDs;
- `sequential/` and `parallel/`: participant logs, trial summaries, standard
  four-bundle exports per participant, GPU samples, and phase timing files;
- `comparisons/<participant>.json`: complete paired numeric comparisons;
- `summary.json`: phase throughput, speedup, efficiency relative to four GPUs,
  per-worker memory/timings, and numeric/nonfinite/fit-validity changes.

The report checks actual UUID assignment, each runner's effective device and
batch, source identity against the plan, image/source settings, hashes, and
coverage for all 32 bundles. It recomputes QC and compares every numeric field
and the exact per-frame fit-validity masks. Numeric differences are reported,
not automatically accepted as accurate. One-second GPU sampling can miss
memory peaks, and per-worker RSS excludes FFmpeg child memory.

After copying the results locally, reporting can be rerun without GPUs:

```bash
uv run --locked python benchmarks/benchmark_parallel.py report \
  --output-folder exports/scaling-JOB
```

If scaling and outputs are satisfactory, the remaining validation is a longer
segment/full participant to check whole-video memory growth, full source
hashing, eye0 rotation, and storage overhead. Then implement and document
production worker scheduling/resume with the measured settings.

## GPU batch screen: job 1146611

All three trials completed sequentially on gpu-1 in order 8, 16, 32, using
the same GPU, rebuilt image, source commit, and lockfile as jobs
1146365/1146366. Each used participant 300, first 600 frames per eye, both
models, eight native threads, and seed `20261022`. All four runners per trial
verified their requested batch size and model parameters on `cuda:0`.

| Batch | Extraction | Video decode/preprocessing/inference | Slower than batch 8 | PyTorch peak allocated | PyTorch peak reserved |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 27.532 s | 19.501 s | Baseline | 227.1 MiB | 354 MiB |
| 16 | 30.195 s | 22.060 s | 9.67% | 983.7 MiB | 1,912 MiB |
| 32 | 29.586 s | 21.352 s | 7.46% | 1,320.7 MiB | 2,870 MiB |

Timed `srun` wall times were 45.037, 47.879, and 47.343 seconds respectively.
Geometry/assembly/NPZ took 3.49–3.58 seconds and model loading 1.38–1.41
seconds. The differences occur mainly in the video stage. One-second samples
peaked at 495, 2,053, and 3,011 MiB total memory on GPU 0. Whole-trial GPU
utilization averages were around 22%, including startup and CPU stages;
these are not steady-state neural-network utilization measurements.

**Keep batch 8.** Larger batches provided no observed speed benefit and
required much larger GPU allocations. This is one trial per size in a fixed
order, so it is evidence for retaining the default, not proof of a global
optimum or a statistically established 7–10% penalty.

All 12 bundle hashes, archive structures, and 600-frame counts passed the
paired audit, and saved QC exactly matched QC recomputed from the arrays.
Both eyelid bundles have 600 valid fits. Pupil valid-fit counts are 539/600
for eye0 and 525/600 for eye1. The actual validity masks and nonfinite
patterns are identical across sizes, so the 61 and 75 failed pupil fits
are shared model/segment outcomes rather than batch-size regressions.

Relative to batch 8, both larger batches have maximum fitted eyelid-coordinate
differences of 0.174826 pixels (eye1 upper curve) and maximum pupil-diameter
differences of 0.0031485 pixels. Raw keypoint-coordinate differences peak
at 0.0001068 pixels; the fitting stage can amplify small keypoint differences.
These results do not establish measurement accuracy or require accepting a
batch-size change, since retaining batch 8 is also fastest in this screen.

The reproducible comparisons are:

```bash
for batch in 16 32; do
  uv run --locked python benchmarks/benchmark_pylids.py compare \
    --reference exports/batches-1146611-b8/trial \
    --candidate "exports/batches-1146611-b${batch}/trial" \
    --output "exports/comparison-1146611-b8-b${batch}.json"
done
```

This screen was followed by the 2,000-frame confirmation in job 1146612
above, reversing the initial order and repeating both finalists. That job
confirmed retaining batch 8. The next measurement is now the one-versus-four
participant-worker benchmark. A full participant/longer run is still needed
to validate whole-video RAM growth, hashing/rotation costs, and safe production settings.
Evidence is under `exports/batches-1146611-b{8,16,32}/` and
`exports/slurm-1146611.out`; these raw copied artifacts are ignored by Git.

## Rebuilt-image smoke results: jobs 1146365 and 1146366

Both runs used participant 300, the first 60 frames of each eye, both models,
batch 8, eight native threads, seed `20261022`, source commit
`5c158eb6c7c094a9a368bf353d9a88b57de3da86`, lockfile SHA-256
`c6c78869cb0f527bfeb432c7bd84e60a2e29247e50f9a3d9582e4e75d9a2d2ce`,
and rebuilt SIF SHA-256
`51b8084f1dccba32f8a6be8343a51ba478cdb93b353b277ff892981e9c63dd76`.
Both report torch 2.12.0+cu126 and CUDA build 12.6. The GPU kernel preflight
passed, and all four GPU runners/model parameters were on `cuda:0` on gpu-1's
Quadro RTX 5000. All four CPU runners were on CPU on compute-9.

| Measurement, both eyes and models | CPU: 1146365 | GPU: 1146366 |
| --- | ---: | ---: |
| Extraction wall time | 15.305 s | 6.546 s |
| Video decode/preprocessing/inference | 11.201 s | 2.705 s |
| Model loading | 1.470 s | 1.387 s |
| Geometry/assembly/NPZ | 0.529 s | 0.518 s |
| Initialization | 16.153 s | 14.874 s |
| Python elapsed before final report | 31.495 s | 21.455 s |
| Timed `srun` wall time | 34.294 s | 24.270 s |
| Python peak RSS | 1.314 GiB | 1.508 GiB |

Extraction speedup is **2.338×**; the video stage is **4.142×** faster. Python
elapsed speedup including initialization is 1.468×, and timed `srun` speedup
is 1.413×. These are one short trial per device on different node types,
not a repeated sustained-throughput comparison. The first GPU video stage
took 1.334 s versus 0.418–0.532 s for subsequent passes, consistent with
startup/warm-up costs. Geometry and model loading are not the first targets
to rewrite based on these results.

The GPU process peaked at 227.1 MiB allocated and 354.0 MiB reserved in the
PyTorch allocator. GPU 0's one-second samples peaked at 495 MiB total memory
and 52% utilization; these samples are too sparse and startup-heavy to infer
steady-state utilization. There is substantial apparent memory headroom for
a small larger-batch screen on the 16-GiB GPU.

Both trials' hashes, archives, frame counts, settings, models, and input
identities passed `compare`. QC was separately recomputed from all eight
NPZ bundles and exactly matched the saved QC. Every bundle has 60 valid fits;
there are no changed nonfinite patterns. CPU/GPU values are not byte-identical:
maximum raw keypoint-coordinate difference was 0.0000763 pixels, maximum
fitted eyelid-coordinate difference was 0.003172 pixels, maximum pupil-center
coordinate difference was 0.00000827 pixels, and maximum pupil-diameter
difference was 0.0000141 pixels. These differences are very small for this
segment, but do not establish model accuracy or agreement over the cohort.
The earlier low eyelid-confidence finding remains.

Reproduce the paired audit/comparison with:

```bash
uv run --locked python benchmarks/benchmark_pylids.py compare \
  --reference exports/benchmark-1146365/trial \
  --candidate exports/benchmark-1146366/trial \
  --output exports/comparison-1146365-1146366.json
```

These smoke tests were followed by the batch screen and repeat confirmation
reported above. No additional image rebuild was needed for either, and the
same image can run the participant-worker scaling benchmark.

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
and resolved the failure in jobs 1146365/1146366 above. To reproduce, build
`GLARE-pylids-extractor-cu126.sif` as described in the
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
   The controller is available as `benchmarks/run_parallel.sh`; job 1147070
   measured 3.94× scaling with unchanged fit-validity masks on short segments.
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
