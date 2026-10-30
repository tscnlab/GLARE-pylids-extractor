"""Apply and verify the CUDA execution policy tested on Nyx.

Each participant uses a fresh process. Native limits must be configured before
importing numerical packages; scoped DLC overrides are safe only for serial
model calls within that process.
"""

from contextlib import contextmanager
import importlib
import os
import random


threadVariables = (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
)


def executionPolicy(threads, seed, containerSha256):
    """Return the numerical execution settings that participate in cache identity."""
    if threads < 1 or not 0 <= seed < 2**32:
        raise ValueError("Positive threads and a seed in [0, 2**32) are required")
    if len(containerSha256) != 64 or any(c not in "0123456789abcdef" for c in containerSha256):
        raise ValueError("A lowercase SIF SHA-256 is required")
    return {
        "device": "cuda:0", "threads": threads, "seed": seed,
        "torch_interop_threads": 1, "opencv_threads": 1,
        "container_sha256": containerSha256,
        "cudnn_benchmark": False, "cudnn_deterministic": False,
        "cudnn_allow_tf32": True, "matmul_allow_tf32": False,
        "float32_matmul_precision": "highest",
    }


def configureThreads(threads):
    """Set native limits before imports and reject Slurm CPU oversubscription."""
    budget = int(os.environ.get("SLURM_CPUS_PER_TASK", "0"))
    if threads < 1 or (budget and threads > budget):
        raise ValueError("Thread count exceeds the allocated CPU budget")
    for name in threadVariables:
        os.environ[name] = str(threads)


def observedTorchPolicy(torch):
    """Read effective Torch thread/backend settings after initialization or model loading."""
    return {
        "threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }


def verifyTorchPolicy(torch, policy):
    """Refuse changed backend/thread settings, including changes made by library imports."""
    observed = observedTorchPolicy(torch)
    if any(policy[key] != value for key, value in observed.items()):
        raise RuntimeError(f"Effective Torch settings differ from the production policy: {observed}")
    return observed


def initializeCuda(policy):
    """Seed libraries, set tested backend flags, and exercise the sole visible GPU.

    Return observed software/device/thread metadata for manifests and logs.
    CPU fallback and multiple visible GPUs are refused.
    """
    configureThreads(policy["threads"])
    import cv2
    import numpy as np
    import torch

    random.seed(policy["seed"])
    np.random.seed(policy["seed"])
    torch.manual_seed(policy["seed"])
    torch.set_num_threads(policy["threads"])
    torch.set_num_interop_threads(policy["torch_interop_threads"])
    cv2.setNumThreads(policy["opencv_threads"])
    torch.backends.cudnn.benchmark = policy["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = policy["cudnn_deterministic"]
    torch.backends.cudnn.allow_tf32 = policy["cudnn_allow_tf32"]
    torch.backends.cuda.matmul.allow_tf32 = policy["matmul_allow_tf32"]
    torch.set_float32_matmul_precision(policy["float32_matmul_precision"])
    observed = verifyTorchPolicy(torch, policy)
    if cv2.getNumThreads() != policy["opencv_threads"]:
        raise RuntimeError("Effective OpenCV thread count differs from the production policy")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Production requires exactly one visible CUDA GPU; CPU fallback refused")
    value = torch.ones(1, device="cuda:0") + 1
    torch.cuda.synchronize(0)
    if value.item() != 2:
        raise RuntimeError("CUDA kernel check failed")
    properties = torch.cuda.get_device_properties(0)
    torch.cuda.reset_peak_memory_stats(0)
    return {
        "gpu_uuid": str(properties.uuid), "gpu_name": properties.name,
        "gpu_total_memory_bytes": properties.total_memory,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch_version": torch.__version__, "cuda_build": torch.version.cuda,
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "opencv_threads": cv2.getNumThreads(), "cuda_kernel_result": value.item(),
        "thread_environment": {name: os.environ[name] for name in threadVariables},
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "observed_torch_policy": observed,
        "policy": policy,
    }


@contextmanager
def configuredInference(policy, metadata, batchSize):
    """Force DLC onto CUDA and verify the actual model, batch and checkpoint.

    Yield a per-bundle evidence dictionary. Restore pinned API functions even
    if inference fails; no export is published unless one checked runner ran.
    """
    from pylidsPipeline.bundle import sha256File
    import torch

    implementation = importlib.import_module("pylids.pylids")
    videos = importlib.import_module("deeplabcut.pose_estimation_pytorch.apis.videos")
    originalAnalyze = implementation.deeplabcut.analyze_videos
    originalRunner = videos.utils.get_pose_inference_runner
    verifyTorchPolicy(torch, policy)
    evidence = {**metadata, "runners": []}

    def explicitDevice(*args, **kwargs):
        """Forward the explicitly selected device through Pylids to DLC."""
        kwargs["device"] = policy["device"]
        return originalAnalyze(*args, **kwargs)

    def checkedRunner(*args, **kwargs):
        """Reject a runner whose resolved model device or batch differs."""
        runner = originalRunner(*args, **kwargs)
        verifyTorchPolicy(torch, policy)
        record = {
            "device": str(runner.device),
            "model_device": str(next(runner.model.parameters()).device),
            "batch_size": runner.batch_size,
            "snapshot": str(runner.snapshot_path),
        }
        if (record["device"] != policy["device"]
                or record["model_device"] != policy["device"]
                or record["batch_size"] != batchSize):
            raise RuntimeError(f"DLC execution settings differ from the production policy: {record}")
        record["snapshot_sha256"] = sha256File(runner.snapshot_path)
        from pathlib import Path

        record["snapshot"] = Path(record["snapshot"]).name
        evidence["runners"].append(record)
        return runner

    implementation.deeplabcut.analyze_videos = explicitDevice
    videos.utils.get_pose_inference_runner = checkedRunner
    try:
        yield evidence
        if len(evidence["runners"]) != 1:
            raise RuntimeError("Expected one verified DLC model runner per fresh bundle")
    finally:
        implementation.deeplabcut.analyze_videos = originalAnalyze
        videos.utils.get_pose_inference_runner = originalRunner
