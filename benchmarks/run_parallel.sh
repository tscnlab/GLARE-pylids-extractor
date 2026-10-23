#!/bin/bash -l
#SBATCH --job-name=GLARE-pylids-scaling
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=01:00:00
#SBATCH --partition=gpu
#SBATCH --exclusive
#SBATCH --output=slurm-%j.out

# Compare identical participant work on one GPU and four distinct GPUs on Nyx.
set -euo pipefail
: "${DATA_ROOT:?Set DATA_ROOT to the root containing participant folders}"
: "${SLURM_JOB_ID:?Submit with sbatch}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:-${PWD}/GLARE-pylids-extractor-cu126.sif}"
THREADS="${THREADS:-8}"
BATCH_SIZE="${BATCH_SIZE:-8}"
FRAMES="${FRAMES:-2000}"
START_FRAME="${START_FRAME:-0}"
SEED="${SEED:-20261022}"
PHASE_ORDER="${PHASE_ORDER:-sequential-first}"
read -r -a participants <<< "${PARTICIPANTS:-300 301 302 303}"
gpu_selection="${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3}}"
read -r -a gpu_ids <<< "${gpu_selection//,/ }"
if [[ ${#participants[@]} -ne 4 || ${#gpu_ids[@]} -ne 4 ]]; then
    printf 'Select exactly four PARTICIPANTS and four GPU_IDS.\n' >&2
    exit 2
fi
if [[ ! "${THREADS}" =~ ^[1-9][0-9]*$ ]] || (( THREADS * 4 > SLURM_CPUS_PER_TASK )); then
    printf 'Need at least four times THREADS CPUs in the allocation.\n' >&2
    exit 2
fi
case "${PHASE_ORDER}" in
    sequential-first) phases=(sequential parallel) ;;
    parallel-first) phases=(parallel sequential) ;;
    *) printf 'PHASE_ORDER must be sequential-first or parallel-first\n' >&2; exit 2 ;;
esac
if [[ "${CONTAINER_IMAGE}" != /* ]]; then
    CONTAINER_IMAGE="${PWD}/${CONTAINER_IMAGE}"
fi
if [[ ! -r "${CONTAINER_IMAGE}" || ! -f "${CONTAINER_IMAGE}" ]]; then
    printf 'Cannot read SIF: %s\n' "${CONTAINER_IMAGE}" >&2
    exit 2
fi

output_folder="${OUTPUT_FOLDER:-${PWD}/exports/scaling-${SLURM_JOB_ID}}"
mkdir -p "$(dirname "${output_folder}")"
mkdir "${output_folder}"
job_work=$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/pylids-scaling-${SLURM_JOB_ID}.XXXXXX")
pids=()
monitor_pid=""
cleanup() {
    # SIGTERM to srun cancels the corresponding worker step on failure/exit.
    if (( ${#pids[@]} )); then
        for pid in "${pids[@]}"; do kill "${pid}" 2>/dev/null || true; done
        for pid in "${pids[@]}"; do wait "${pid}" 2>/dev/null || true; done
    fi
    if [[ -n "${monitor_pid}" ]]; then
        kill "${monitor_pid}" 2>/dev/null || true
        wait "${monitor_pid}" 2>/dev/null || true
    fi
    rm -rf -- "${job_work}"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

export APPTAINERENV_SLURM_JOB_ID="${SLURM_JOB_ID}"
export APPTAINERENV_SLURM_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK}"
export APPTAINERENV_GLARE_CONTAINER_SHA256
APPTAINERENV_GLARE_CONTAINER_SHA256=$(sha256sum "${CONTAINER_IMAGE}" | cut -d ' ' -f 1)
printf '%s  %s\n' "${APPTAINERENV_GLARE_CONTAINER_SHA256}" "${CONTAINER_IMAGE}" \
    > "${output_folder}/container.sha256"
for variable in OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS; do
    export "APPTAINERENV_${variable}=${THREADS}"
done
export APPTAINERENV_CUDA_VISIBLE_DEVICES
APPTAINERENV_CUDA_VISIBLE_DEVICES=$(IFS=,; printf '%s' "${gpu_ids[*]}")
srun --exact --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" nvidia-smi \
    > "${output_folder}/nvidia-smi.txt"
expected_source=$(srun --exact --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    apptainer exec --cleanenv --nv --bind "${PWD}:/workspace:ro" \
    --bind "${DATA_ROOT}:/data:ro" --bind "${output_folder}:/exports" \
    "${CONTAINER_IMAGE}" /app/.venv/bin/python \
    /workspace/benchmarks/benchmark_parallel.py plan \
    --data-folder /data --output-folder /exports \
    --participants "${participants[@]}" --gpus "${gpu_ids[@]}" \
    --threads "${THREADS}" --batch-size "${BATCH_SIZE}" --frames "${FRAMES}" \
    --start-frame "${START_FRAME}" --seed "${SEED}" --phase-order "${PHASE_ORDER}")

# Copy all writable model caches before timing either phase. Each container
# gets its own mount at the original absolute path stored in the DLC configs.
for phase in "${phases[@]}"; do
    mkdir "${output_folder}/${phase}"
    for participant in "${participants[@]}"; do
        work="${job_work}/${phase}/${participant}"
        mkdir -p "${work}/tmp"
        apptainer exec --cleanenv --bind "${work}:/work" "${CONTAINER_IMAGE}" \
            cp -R /opt/pylids-config /work/model-cache
    done
done

launch_worker() {
    # Background srun directly so cleanup owns the actual step process ID.
    local phase="$1" participant="$2" gpu="$3"
    local work="${job_work}/${phase}/${participant}"
    APPTAINERENV_CUDA_VISIBLE_DEVICES="${gpu}" \
    APPTAINERENV_SLURM_CPUS_PER_TASK="${THREADS}" \
    APPTAINERENV_TMPDIR=/work/tmp \
    APPTAINERENV_MPLCONFIGDIR=/work/matplotlib \
    APPTAINERENV_NUMBA_CACHE_DIR=/work/numba \
    srun --exclusive --exact --ntasks=1 --cpus-per-task="${THREADS}" \
        apptainer exec --cleanenv --nv \
        --bind "${PWD}:/workspace:ro" --bind "${DATA_ROOT}:/data:ro" \
        --bind "${output_folder}:/exports" --bind "${work}:/work" \
        --bind "${work}/model-cache:/opt/pylids-config" \
        "${CONTAINER_IMAGE}" /app/.venv/bin/python \
        /workspace/benchmarks/benchmark_pylids.py run \
        --data-folder "/data/${participant}" \
        --output-folder "/exports/${phase}/${participant}" \
        --work-folder /work/prepared --device cuda --threads "${THREADS}" \
        --batch-size "${BATCH_SIZE}" --frames "${FRAMES}" \
        --start-frame "${START_FRAME}" --seed "${SEED}" \
        --expected-source "${expected_source}" \
        > "${output_folder}/${phase}/${participant}.log" 2>&1 &
    pids+=("$!")
}

for phase in "${phases[@]}"; do
    nvidia-smi --query-gpu=timestamp,index,uuid,utilization.gpu,memory.used \
        --format=csv -l 1 > "${output_folder}/${phase}/gpu.csv" &
    monitor_pid=$!
    started=$(date +%s.%N)
    for index in 0 1 2 3; do
        gpu_index=0
        if [[ "${phase}" == parallel ]]; then gpu_index="${index}"; fi
        launch_worker "${phase}" "${participants[index]}" "${gpu_ids[gpu_index]}"
        if [[ "${phase}" == sequential ]]; then
            wait "${pids[0]}"
            pids=()
        fi
    done
    if (( ${#pids[@]} )); then
        for pid in "${pids[@]}"; do wait "${pid}"; done
    fi
    pids=()
    ended=$(date +%s.%N)
    printf '{"start_epoch_seconds": %s, "end_epoch_seconds": %s}\n' \
        "${started}" "${ended}" > "${output_folder}/${phase}/timing.json"
    kill "${monitor_pid}" 2>/dev/null || true
    wait "${monitor_pid}" 2>/dev/null || true
    monitor_pid=""
done

# Reporting needs NumPy from the image, but neither CUDA nor writable models.
srun --exact --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    apptainer exec --cleanenv --bind "${PWD}:/workspace:ro" \
    --bind "${output_folder}:/exports" "${CONTAINER_IMAGE}" \
    /app/.venv/bin/python /workspace/benchmarks/benchmark_parallel.py report \
    --output-folder /exports
