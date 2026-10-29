# Production GPU launcher

`run.sh` runs a whole-participant queue on one exclusive Nyx GPU node using
the existing CUDA 12.6 SIF. Defaults are four GPU lanes, eight native threads
per lane, batch 8, seed `20261022`, and pupil keypoint cutoff **0.3**. Both
eyes and both models are always included. Full videos are the default;
`FRAMES=2000` selects a separate bounded smoke test starting at frame zero.

The four-worker full-length configuration passed job **1147298** on participants
300–303: all 16 feature bundles retained complete frame coverage, with a total
walltime of 4 h 04 min. Sampled concurrent process-tree RSS was approximately
38 GiB; these samples are not Slurm MaxRSS. Retain 32 CPUs and 128 GiB RAM,
with 32 GiB per lane, for headroom on the remaining recordings.
This is a Linux/Slurm/Apptainer launcher; no host Python installation is needed.
It uses host `flock`, `sha256sum`, `nvidia-smi`, and `/proc`.

## First smoke test

Push the committed checkout and pull it on Nyx. Code must be clean and remain
unchanged while running or resuming. No image rebuild is needed.

```bash
export DATA_ROOT=/path/to/raw-pupillometry
export CONTAINER_IMAGE="$PWD/GLARE-pylids-extractor-cu126.sif"
PARTICIPANTS="300 301 302 303" EXPECTED_PARTICIPANTS=4 FRAMES=2000 \
  OUTPUT_ROOT="$PWD/exports/production-smoke" \
  sbatch --time=01:00:00 run.sh
```

After it finishes, repeat the same command with `RESUME=1`. The new attempt
should verify and reuse all four participants, without new inference or video
preparation. The original bundles must remain byte-identical. Inspect
`plan.json`, the attempt summary, and the pupil manifests' recorded 0.3 cutoff.
Smoke-test source hashes intentionally have partial/not-computed scope, so
these results cannot substitute for full exports.

## Full-length concurrency validation, then the cohort

Concurrency validation is complete. The original recordings contain ten
confirmed damaged MJPEG frames in the inspected warning windows; this is a
source-data QC issue. See [decoder inspection](decoder-qc.md) for exact frame
flags, limitations and reproducible review instructions. Production inference
and the container do not need changes for this issue.

For a **fresh full-cohort export**, use a new output root and the following
command from a clean checkout on Nyx. Set the two input paths for your cluster.
The original-volume inventory contains 24 participants; the inventory guard
refuses to silently run a smaller cluster copy. This reruns the pilot participants
as part of one complete export. The GPU partition reports `MaxTime=UNLIMITED`;
request 48 hours, with an initial estimate of approximately 24–28 hours based
on the four-participant pilot. Allow approximately 50 GiB for NPZ exports plus
logs and metadata, and retain the checkout unchanged while the job runs.

```bash
export DATA_ROOT=/path/to/raw-pupillometry
export CONTAINER_IMAGE="$PWD/GLARE-pylids-extractor-cu126.sif"
unset PARTICIPANTS MAX_PARTICIPANTS
EXPECTED_PARTICIPANTS=24 FRAMES=0 RESUME=0 \
  WORKERS=4 THREADS=8 WORKER_MEM_GB=32 BATCH_SIZE=8 \
  PUPIL_KEYPOINT_CUTOFF=0.3 \
  OUTPUT_ROOT=/path/to/new-full-cohort-output \
  sbatch --job-name=pylids-full-cohort --cpus-per-task=32 \
    --mem=128G --time=2-00:00:00 run.sh
```

The staged validation/resume workflow below remains available for future datasets.

Plan **all** participants, but schedule just the four largest input pairs for
the first full-length attempt. Size is a scheduling heuristic, not proof of
recording duration. This exercises more participants and helps expose memory
pressure without committing to the entire queue:

```bash
MAX_PARTICIPANTS=4 OUTPUT_ROOT="$PWD/exports/full-cohort" \
  sbatch --time=12:00:00 run.sh
```

Keep `PARTICIPANTS` and `FRAMES` unset for that command (the preceding smoke
example sets them only for its own submission). Check full frame counts,
runtime, memory headroom and representative eyelid overlays before continuing.
An attempt summary with `scope: participant_subset` covers only those four;
it does not certify completion of the whole cohort.

Once that passes, resume the **same** plan without its scheduling limit:

```bash
RESUME=1 OUTPUT_ROOT="$PWD/exports/full-cohort" sbatch run.sh
```

The first four participants are verified and reused; the rest are extracted.
`MAX_PARTICIPANTS` limits one attempt only and is not part of numerical cache
identity. Repeated resumptions can finish work interrupted by a time limit.

For a fixed selected cohort instead, supply `PARTICIPANTS="300 301 ..."` on
every submission against that output root. `EXPECTED_PARTICIPANTS=N` is an
optional inventory guard. A final tagged version is recommended;
`REQUIRE_RELEASE=1` enforces the repository's existing clean/version-tag rule.
Apply it from the initial plan and keep the same release throughout its runs.

## What is fixed and verified

- Inputs must contain one unambiguous eye pair per participant. Relative
  paths, sizes and mtimes are inventoried; full extraction hashes each raw
  source once for both features. Each eye must retain its own complete length.
- Every lane has a separate writable model cache at `/opt/pylids-config` and
  independent temporary storage. Each participant runs in a fresh interpreter;
  temporary prepared videos are removed after success or ordinary failure.
  The shell removes all job scratch when its steps exit.
- `GPU_IDS` defaults to the allocation's `CUDA_VISIBLE_DEVICES`, falling back
  to `0,1,2,3` on Nyx's exclusive node. The first `WORKERS` selectors are used.
  Disposable preflight processes require exactly one visible GPU, execute a
  CUDA kernel, and verify distinct physical GPU UUIDs across lanes. No CPU
  fallback is allowed. All lanes pass preflight before claiming participants.
- The actual DLC model device, runner device, batch and checkpoint SHA-256
  are checked for each fresh bundle. Native threads, Torch interop threads,
  OpenCV threads, seeds and backend flags are explicit and recorded. Seeds
  do not imply bit-for-bit deterministic CUDA results; the tested backend
  policy does not enable deterministic algorithms.
- Bundle manifests include numerical execution settings in cache identity,
  plus observed device/thread/checkpoint evidence. The SIF SHA-256, exact
  extractor provenance and full source hashes accompany full exports.
- The shared queue claims each participant once per attempt. Failures are
  logged and other participants continue. Any failure or incomplete lane
  produces a nonzero job result; low measurement confidence alone does not.

## Resume and failure handling

Set `RESUME=1` and use the same data, source checkout, SIF, participant
selection and numerical settings. A changed plan is refused. Another running
launcher cannot acquire the same output-root lock. GPU selectors and the
per-attempt scheduling limit may change; the worker count and numerical
policy remain fixed. Changing a numerical policy requires a new output root.

Completed full-length participants are skipped only after their raw source hashes,
NPZ/QC hashes, archive CRCs, execution evidence and frame coverage pass. A
partially completed participant reuses its verified feature bundles and runs
the remaining models. An incomplete or mismatched three-file bundle is
reported as a conflict, never silently overwritten. Use a new output root or
investigate that bundle explicitly. A process interrupted before publication
can leave a hidden staging folder; it is not a completed bundle and is not
used for reuse.

Output layout:

```text
OUTPUT_ROOT/
  plan.json
  300/eye0/eyelid/{dlc_annotation.npz,qc.json,manifest.json}
  ...
  .runs/run-JOB-IDENTIFIER/
    attempt.json
    state.json
    summary.json
    gpus.json
    container.sha256
    nvidia-smi.txt
    gpu.csv
    node-memory.csv
    lane-0.log
    lane-0-memory.csv
    lane-0-runtime.json
    300.log
    300.json
    ...
```

`summary.json` reports attempt scope, terminal participant states, GPU lane
evidence and per-participant runtime/fit coverage. Participant reports include
process-lifetime peak Python RSS and PyTorch peak allocated/reserved memory.
Lane CSVs sample child-process-tree RSS every second, including FFmpeg; shared
pages may be counted twice and short peaks can be missed. `node-memory.csv`
records total/available node RAM, not job-exclusive usage. Retain Slurm
accounting when available; none of these samples is cgroup/Slurm MaxRSS.

Adjust `WORKERS`, `THREADS`, `WORKER_MEM_GB`, or Slurm resources only when
needed. CPU and memory oversubscription are rejected before extraction.
The eight-thread/batch-8 settings remain the measured baseline.

Production logs and manifests are internal reproducibility records, not an
automatically de-identified publication package. See [publication notes](publication.md).
