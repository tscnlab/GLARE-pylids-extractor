#!/bin/bash -l
#SBATCH --job-name=GLARE-pylids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --partition=gpu
#SBATCH --exclusive
#SBATCH --output=slurm-%j.out

# Measured Nyx settings. Change these together with the Slurm allocation above.
set -euo pipefail
# Report shell failures even when extraction has not started or stdout is redirected.
trap 'status=$?; printf "ERROR: %s:%s: %s (exit %s)\n" "$0" "$LINENO" "$BASH_COMMAND" "$status" >&2; exit "$status"' ERR
WORKERS=4
THREADS=8
WORKER_MEM_GB=32
BATCH_SIZE=8
SEED=20261022
PUPIL_KEYPOINT_CUTOFF=0.3
EXPECTED_PARTICIPANTS=24
: "${DATA_ROOT:?Set DATA_ROOT to the participant input root}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT to a new publication export directory}"
: "${SLURM_JOB_ID:?Submit with sbatch}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:-${PWD}/GLARE-pylids-extractor.sif}"
LOG_ROOT="${PWD}/logs/pylids-${SLURM_JOB_ID}"
for name in DATA_ROOT OUTPUT_ROOT CONTAINER_IMAGE; do
    if [[ "${!name}" != /* ]]; then printf -v "$name" '%s/%s' "$PWD" "${!name}"; fi
done
printf 'Job %s on %s\nInput: %s\nOutput: %s\nImage: %s\n' \
    "$SLURM_JOB_ID" "${HOSTNAME:-unknown}" "$DATA_ROOT" "$OUTPUT_ROOT" "$CONTAINER_IMAGE"
if [[ ! -d "$DATA_ROOT" ]]; then
    printf 'ERROR: Input directory does not exist or is inaccessible: %s\n' "$DATA_ROOT" >&2
    exit 2
fi
if [[ ! -f "$CONTAINER_IMAGE" || ! -r "$CONTAINER_IMAGE" ]]; then
    printf 'ERROR: Container image is missing or unreadable: %s\n' "$CONTAINER_IMAGE" >&2
    exit 2
fi
[[ "${SLURM_JOB_NUM_NODES:-1}" == 1 ]]
(( WORKERS * THREADS <= SLURM_CPUS_PER_TASK ))
if [[ -n "${SLURM_MEM_PER_NODE:-}" && "$SLURM_MEM_PER_NODE" != 0 ]]; then
    (( WORKERS * WORKER_MEM_GB * 1024 <= SLURM_MEM_PER_NODE ))
fi
mkdir -p "$(dirname "$OUTPUT_ROOT")" "$(dirname "$LOG_ROOT")"
mkdir "$OUTPUT_ROOT" "$LOG_ROOT"
cp run.sh "$LOG_ROOT/run.sh"
printf 'DATA_ROOT=%q OUTPUT_ROOT=%q CONTAINER_IMAGE=%q sbatch run.sh ' \
    "$DATA_ROOT" "$OUTPUT_ROOT" "$CONTAINER_IMAGE" > "$LOG_ROOT/command.txt"
if (( $# )); then
    printf '%q ' "$@" >> "$LOG_ROOT/command.txt"
fi
printf '\n' >> "$LOG_ROOT/command.txt"
export APPTAINERENV_GLARE_CONTAINER_SHA256
APPTAINERENV_GLARE_CONTAINER_SHA256=$(sha256sum "$CONTAINER_IMAGE" | cut -d ' ' -f 1)
printf '%s  %s\n' "$APPTAINERENV_GLARE_CONTAINER_SHA256" "$CONTAINER_IMAGE" > "$LOG_ROOT/container.sha256"
nvidia-smi > "$LOG_ROOT/nvidia-smi.txt"
# Separate writable caches retain the absolute model paths embedded in DLC configs.
job_work=$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/pylids-${SLURM_JOB_ID}.XXXXXX")
pids=()
cleanup() {
    set +u
    for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
    for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
    rm -rf -- "$job_work"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
gpu_selection="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
read -r -a gpus <<< "${gpu_selection//,/ }"
if (( ${#gpus[@]} == 0 )); then gpus=(0 1 2 3); fi
(( ${#gpus[@]} >= WORKERS ))
# Numeric selectors avoid aliases that could assign the same physical GPU twice.
for ((lane=0; lane<WORKERS; lane++)); do
    [[ "${gpus[lane]}" =~ ^[0-9]+$ ]]
    for ((other=0; other<lane; other++)); do [[ "${gpus[lane]}" != "${gpus[other]}" ]]; done
    mkdir -p "$job_work/$lane/tmp" "$job_work/$lane/prepared"
    apptainer exec --cleanenv --bind "$job_work/$lane:/work" "$CONTAINER_IMAGE" \
        cp -R /opt/pylids-config /work/model-cache
    APPTAINERENV_CUDA_VISIBLE_DEVICES="${gpus[lane]}" \
    APPTAINERENV_SLURM_CPUS_PER_TASK="$THREADS" APPTAINERENV_TMPDIR=/work/tmp \
    APPTAINERENV_MPLCONFIGDIR=/work/matplotlib APPTAINERENV_NUMBA_CACHE_DIR=/work/numba \
    srun --exclusive --exact --ntasks=1 --cpus-per-task="$THREADS" --mem="${WORKER_MEM_GB}G" \
        apptainer exec --cleanenv --nv --bind "$PWD:/workspace:ro" \
        --bind "$DATA_ROOT:/data:ro" --bind "$OUTPUT_ROOT:/exports" --bind "$LOG_ROOT:/logs" \
        --bind "$job_work/$lane:/work" --bind "$job_work/$lane/model-cache:/opt/pylids-config" \
        "$CONTAINER_IMAGE" /app/.venv/bin/python /workspace/extract_parallel.py lane \
        --data-folder /data --output-folder /exports --log-folder /logs --work-folder /work/prepared \
        --lane-index "$lane" --workers "$WORKERS" --threads "$THREADS" --batch-size "$BATCH_SIZE" \
        --seed "$SEED" --pupil-keypoint-cutoff "$PUPIL_KEYPOINT_CUTOFF" \
        --expected-participants "$EXPECTED_PARTICIPANTS" "$@" > "$LOG_ROOT/lane-$lane.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
pids=()
exit "$status"
