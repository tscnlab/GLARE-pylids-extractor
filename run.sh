#!/bin/bash -l
#SBATCH --job-name=GLARE-pylids-full
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --partition=gpu
#SBATCH --exclusive
#SBATCH --output=slurm-%j.out

# One node, up to four private-cache GPU lanes, whole participants per process.
# Override resources with sbatch; four full-length workers remain a pilot budget.
set -euo pipefail
: "${DATA_ROOT:?Set DATA_ROOT to the root containing participant folders}"
: "${SLURM_JOB_ID:?Submit with sbatch}"
: "${SLURM_CPUS_PER_TASK:?A Slurm CPU allocation is required}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:-${PWD}/GLARE-pylids-extractor-cu126.sif}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PWD}/exports/full-cohort}"
WORKERS="${WORKERS:-4}"
THREADS="${THREADS:-8}"
WORKER_MEM_GB="${WORKER_MEM_GB:-32}"
BATCH_SIZE="${BATCH_SIZE:-8}"
FRAMES="${FRAMES:-0}"
SEED="${SEED:-20261022}"
PUPIL_KEYPOINT_CUTOFF="${PUPIL_KEYPOINT_CUTOFF:-0.3}"
for name in WORKERS THREADS WORKER_MEM_GB BATCH_SIZE; do
    if [[ ! "${!name}" =~ ^[1-9][0-9]*$ ]]; then
        printf '%s must be a positive integer.\n' "${name}" >&2
        exit 2
    fi
done
if [[ ! "${FRAMES}" =~ ^[0-9]+$ || ! "${SEED}" =~ ^[0-9]+$ ]]; then
    printf 'FRAMES and SEED must be nonnegative integers.\n' >&2
    exit 2
fi
if (( WORKERS > 4 || WORKERS * THREADS > SLURM_CPUS_PER_TASK )); then
    printf 'Use 1–4 workers with thread limits within the CPU allocation.\n' >&2
    exit 2
fi
if [[ "${SLURM_JOB_NUM_NODES:-1}" != 1 ]]; then
    printf 'This launcher supports one node per job.\n' >&2
    exit 2
fi
if [[ -n "${SLURM_MEM_PER_NODE:-}" && "${SLURM_MEM_PER_NODE}" != 0 ]] && \
        (( WORKERS * WORKER_MEM_GB * 1024 > SLURM_MEM_PER_NODE )); then
    printf 'Worker memory budgets exceed the node memory allocation.\n' >&2
    exit 2
fi
if [[ "${CONTAINER_IMAGE}" != /* ]]; then CONTAINER_IMAGE="${PWD}/${CONTAINER_IMAGE}"; fi
if [[ "${OUTPUT_ROOT}" != /* ]]; then OUTPUT_ROOT="${PWD}/${OUTPUT_ROOT}"; fi
if [[ "${DATA_ROOT}" != /* ]]; then DATA_ROOT="${PWD}/${DATA_ROOT}"; fi
if [[ ! -r "${CONTAINER_IMAGE}" || ! -f "${CONTAINER_IMAGE}" || ! -d "${DATA_ROOT}" ]]; then
    printf 'A readable SIF and existing DATA_ROOT are required.\n' >&2
    exit 2
fi
gpu_selection="${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3}}"
read -r -a gpu_ids <<< "${gpu_selection//,/ }"
if (( ${#gpu_ids[@]} < WORKERS )); then
    printf 'Need at least one GPU_IDS selector per worker.\n' >&2
    exit 2
fi
gpu_ids=("${gpu_ids[@]:0:WORKERS}")
participants=()
if [[ -n "${PARTICIPANTS:-}" ]]; then read -r -a participants <<< "${PARTICIPANTS}"; fi

mkdir -p "$(dirname "${OUTPUT_ROOT}")"
if [[ "${RESUME:-0}" == 1 ]]; then
    test -d "${OUTPUT_ROOT}"
else
    mkdir "${OUTPUT_ROOT}"
fi
# Hold this descriptor until all Slurm steps exit, including on cancellation.
# It prevents two launchers from publishing into the same output root.
exec 9>"${OUTPUT_ROOT}/.launcher.lock"
if ! flock -n 9; then
    printf 'Another launcher is using OUTPUT_ROOT.\n' >&2
    exit 2
fi
job_work=$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/pylids-full-${SLURM_JOB_ID}.XXXXXX")
pids=()
monitor_pids=()
cleanup() {
    # Kill only the steps and scratch directory created by this invocation.
    # Older Bash treats empty arrays as unset under nounset; cleanup must run
    # even when a failure happened before the first worker was launched.
    set +u
    for pid in "${pids[@]}" "${monitor_pids[@]}"; do kill "${pid}" 2>/dev/null || true; done
    for pid in "${pids[@]}" "${monitor_pids[@]}"; do wait "${pid}" 2>/dev/null || true; done
    rm -rf -- "${job_work}"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

export APPTAINERENV_SLURM_JOB_ID="${SLURM_JOB_ID}"
export APPTAINERENV_SLURM_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK}"
container_sha=$(sha256sum "${CONTAINER_IMAGE}" | cut -d ' ' -f 1)
plan_options=(--data-folder /data --workers "${WORKERS}" --threads "${THREADS}"
    --batch-size "${BATCH_SIZE}" --frames "${FRAMES}" --seed "${SEED}"
    --pupil-keypoint-cutoff "${PUPIL_KEYPOINT_CUTOFF}" --container-sha256 "${container_sha}"
    --gpus "${gpu_ids[@]}")
if (( ${#participants[@]} )); then plan_options+=(--participants "${participants[@]}"); fi
if [[ -n "${EXPECTED_PARTICIPANTS:-}" ]]; then plan_options+=(--expected-participants "${EXPECTED_PARTICIPANTS}"); fi
if [[ -n "${MAX_PARTICIPANTS:-}" ]]; then plan_options+=(--max-participants "${MAX_PARTICIPANTS}"); fi
if [[ "${RESUME:-0}" == 1 ]]; then plan_options+=(--resume); fi
if [[ "${REQUIRE_RELEASE:-0}" == 1 ]]; then plan_options+=(--require-release); fi
run_id=$(srun --exact --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    apptainer exec --cleanenv --bind "${PWD}:/workspace:ro" \
    --bind "${DATA_ROOT}:/data:ro" --bind "${OUTPUT_ROOT}:/exports" \
    "${CONTAINER_IMAGE}" /app/.venv/bin/python /workspace/extract_parallel.py \
    --output-folder /exports plan "${plan_options[@]}")
attempt="${OUTPUT_ROOT}/.runs/${run_id}"
printf 'Plan: %s/plan.json\nAttempt: %s\nSIF SHA-256: %s\n' "${OUTPUT_ROOT}" "${attempt}" "${container_sha}"
printf '%s  %s\n' "${container_sha}" "${CONTAINER_IMAGE}" > "${attempt}/container.sha256"
srun --exact --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" nvidia-smi > "${attempt}/nvidia-smi.txt"

# Pylids writes its model index on import. Preserve the absolute project paths
# embedded in DLC's configs with a separate cache mount for every GPU lane.
for ((lane=0; lane<WORKERS; lane++)); do
    mkdir -p "${job_work}/${lane}/tmp" "${job_work}/${lane}/prepared"
    apptainer exec --cleanenv --bind "${job_work}/${lane}:/work" "${CONTAINER_IMAGE}" \
        cp -R /opt/pylids-config /work/model-cache
done
nvidia-smi --query-gpu=timestamp,index,uuid,utilization.gpu,memory.used \
    --format=csv -l 1 > "${attempt}/gpu.csv" &
monitor_pids+=("$!")
(
    printf 'epoch_seconds,mem_total_kib,mem_available_kib\n'
    while true; do
        stamp=$(date +%s)
        awk -v stamp="${stamp}" '/^MemTotal:/ {total=$2} /^MemAvailable:/ {available=$2} END {print stamp "," total "," available}' /proc/meminfo
        sleep 1
    done
) > "${attempt}/node-memory.csv" &
monitor_pids+=("$!")

for ((lane=0; lane<WORKERS; lane++)); do
    APPTAINERENV_CUDA_VISIBLE_DEVICES="${gpu_ids[lane]}" \
    APPTAINERENV_SLURM_CPUS_PER_TASK="${THREADS}" \
    APPTAINERENV_TMPDIR=/work/tmp APPTAINERENV_MPLCONFIGDIR=/work/matplotlib \
    APPTAINERENV_NUMBA_CACHE_DIR=/work/numba \
    srun --exclusive --exact --ntasks=1 --cpus-per-task="${THREADS}" --mem="${WORKER_MEM_GB}G" \
        apptainer exec --cleanenv --nv --bind "${PWD}:/workspace:ro" \
        --bind "${DATA_ROOT}:/data:ro" --bind "${OUTPUT_ROOT}:/exports" \
        --bind "${job_work}/${lane}:/work" --bind "${job_work}/${lane}/model-cache:/opt/pylids-config" \
        "${CONTAINER_IMAGE}" /app/.venv/bin/python /workspace/extract_parallel.py \
        --output-folder /exports --run-id "${run_id}" lane \
        --data-folder /data --work-folder /work/prepared --lane-index "${lane}" \
        > "${attempt}/lane-${lane}.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "${pid}" || status=1; done
pids=()
for pid in "${monitor_pids[@]}"; do kill "${pid}" 2>/dev/null || true; done
for pid in "${monitor_pids[@]}"; do wait "${pid}" 2>/dev/null || true; done
monitor_pids=()
srun --exact --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    apptainer exec --cleanenv --bind "${PWD}:/workspace:ro" --bind "${OUTPUT_ROOT}:/exports" \
    "${CONTAINER_IMAGE}" /app/.venv/bin/python /workspace/extract_parallel.py \
    --output-folder /exports --run-id "${run_id}" report || status=1
exit "${status}"
