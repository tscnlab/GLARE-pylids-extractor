#!/bin/bash -l
#SBATCH --job-name=GLARE-pylids-test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --partition=compute
#SBATCH --output=slurm-%j.out

# One fresh trial, both eyes/models. FRAMES=0 selects a full-length pilot.
# Launch from the repository root.
set -euo pipefail
: "${DATA_ROOT:?Set DATA_ROOT to the root containing participant folders}"
: "${SLURM_JOB_ID:?Submit this script with sbatch}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:-${PWD}/GLARE-pylids-extractor.sif}"
DEVICE="${DEVICE:-cpu}"
PARTICIPANT="${PARTICIPANT:-300}"
BATCH_SIZE="${BATCH_SIZE:-8}"
THREADS="${THREADS:-${SLURM_CPUS_PER_TASK}}"
FRAMES="${FRAMES:-60}"
START_FRAME="${START_FRAME:-0}"
if [[ "${CONTAINER_IMAGE}" != /* ]]; then
    CONTAINER_IMAGE="${PWD}/${CONTAINER_IMAGE}"
fi
if [[ ! -r "${CONTAINER_IMAGE}" || ! -f "${CONTAINER_IMAGE}" ]]; then
    printf 'Cannot read SIF: %s\n' "${CONTAINER_IMAGE}" >&2
    exit 2
fi
if [[ ! -d "${DATA_ROOT}/${PARTICIPANT}" ]]; then
    printf 'Cannot read participant folder: %s/%s\n' "${DATA_ROOT}" "${PARTICIPANT}" >&2
    exit 2
fi
container_options=(--cleanenv)
case "${DEVICE}" in
    cpu) export APPTAINERENV_CUDA_VISIBLE_DEVICES="" ;;
    cuda)
        container_options+=(--nv)
        # On Nyx the exclusive node supplies GPUs without a GRES request.
        # Respect a scheduler-provided device selection unless GPU_ID is set.
        visible_gpus="${CUDA_VISIBLE_DEVICES:-0}"
        export APPTAINERENV_CUDA_VISIBLE_DEVICES="${GPU_ID:-${visible_gpus%%,*}}"
        ;;
    *) printf 'DEVICE must be cpu or cuda\n' >&2; exit 2 ;;
esac

run_label=benchmark
if [[ "${FRAMES}" == 0 ]]; then run_label=pilot; fi
output_folder="${OUTPUT_FOLDER:-${PWD}/exports/${run_label}-${SLURM_JOB_ID}}"
mkdir -p "$(dirname "${output_folder}")"
mkdir "${output_folder}"  # Fail if a previous trial could be reused.
job_work=$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/pylids-${SLURM_JOB_ID}.XXXXXX")
monitor_pid=""
cleanup() {
    # Each job owns its writable model cache and temporary DLC HDF5 files.
    if [[ -n "${monitor_pid}" ]]; then
        kill "${monitor_pid}" 2>/dev/null || true
        wait "${monitor_pid}" 2>/dev/null || true
    fi
    rm -rf -- "${job_work}"
}
trap cleanup EXIT
mkdir "${job_work}/tmp"

export APPTAINERENV_TMPDIR=/work/tmp
export APPTAINERENV_MPLCONFIGDIR=/work/matplotlib
export APPTAINERENV_NUMBA_CACHE_DIR=/work/numba
export APPTAINERENV_SLURM_JOB_ID="${SLURM_JOB_ID}"
export APPTAINERENV_SLURM_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK}"
export APPTAINERENV_GLARE_CONTAINER_SHA256
APPTAINERENV_GLARE_CONTAINER_SHA256=$(sha256sum "${CONTAINER_IMAGE}" | cut -d ' ' -f 1)
printf '%s  %s\n' "${APPTAINERENV_GLARE_CONTAINER_SHA256}" "${CONTAINER_IMAGE}" \
    > "${output_folder}/container.sha256"
for variable in OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS; do
    export "APPTAINERENV_${variable}=${THREADS}"
done

# Keep the original model path: the bundled DLC configs contain absolute paths.
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    apptainer exec --cleanenv --bind "${job_work}:/work" "${CONTAINER_IMAGE}" \
    cp -R /opt/pylids-config /work/model-cache

if [[ "${DEVICE}" == cuda ]]; then
    srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" nvidia-smi \
        > "${output_folder}/nvidia-smi.txt"
    # Sample all node GPUs and retain UUIDs. Samples can miss brief memory peaks.
    nvidia-smi --query-gpu=timestamp,index,uuid,utilization.gpu,memory.used \
        --format=csv -l 1 > "${output_folder}/gpu.csv" &
    monitor_pid=$!
fi

time srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    apptainer exec "${container_options[@]}" \
    --bind "${PWD}:/workspace:ro" \
    --bind "${DATA_ROOT}:/data:ro" \
    --bind "${output_folder}:/exports" \
    --bind "${job_work}:/work" \
    --bind "${job_work}/model-cache:/opt/pylids-config" \
    "${CONTAINER_IMAGE}" \
    /app/.venv/bin/python /workspace/benchmarks/benchmark_pylids.py run \
    --data-folder "/data/${PARTICIPANT}" --output-folder /exports/trial \
    --work-folder /work/prepared --device "${DEVICE}" \
    --batch-size "${BATCH_SIZE}" --threads "${THREADS}" \
    --start-frame "${START_FRAME}" --frames "${FRAMES}" "$@"
