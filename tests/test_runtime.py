"""Verify CUDA preflight and explicit numerical settings using lightweight doubles."""

import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from pylidsPipeline.runtime import executionPolicy, initializeCuda, threadVariables, verifyTorchPolicy


class RuntimeTests(unittest.TestCase):
    """Ensure a GPU request cannot silently turn into CPU or multi-GPU execution."""

    def setUp(self):
        """Build a Torch/CV2 double with the production policy's observed properties."""
        self.policy = executionPolicy(8, 20261022, "a"*64)
        self.torch = SimpleNamespace(
            __version__="test", version=SimpleNamespace(cuda="12.6"),
            manual_seed=Mock(), set_num_threads=Mock(), set_num_interop_threads=Mock(),
            get_num_threads=lambda: 8, get_num_interop_threads=lambda: 1,
            set_float32_matmul_precision=Mock(), get_float32_matmul_precision=lambda: "highest",
            ones=lambda count, device: np.ones(count),
            backends=SimpleNamespace(cudnn=SimpleNamespace(), cuda=SimpleNamespace(matmul=SimpleNamespace())),
            cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 1,
                                 synchronize=Mock(), reset_peak_memory_stats=Mock(),
                                 get_device_properties=lambda index: SimpleNamespace(uuid="GPU-test", name="test", total_memory=1024)),
        )
        self.cv2 = SimpleNamespace(setNumThreads=Mock(), getNumThreads=lambda: 1)

    def test_cuda_policy_is_applied_seeded_and_recorded(self):
        """All native limits/backend flags and a successful kernel result are observed."""
        with patch.dict("sys.modules", {"torch": self.torch, "cv2": self.cv2}), \
                patch.dict(os.environ, {"SLURM_CPUS_PER_TASK": "8", "CUDA_VISIBLE_DEVICES": "GPU-test"}):
            result = initializeCuda(self.policy)
            self.assertTrue(all(os.environ[name] == "8" for name in threadVariables))
        self.assertEqual(result["cuda_kernel_result"], 2)
        self.assertEqual(result["gpu_uuid"], "GPU-test")
        self.assertEqual(result["opencv_threads"], 1)
        self.torch.manual_seed.assert_called_once_with(20261022)
        self.assertFalse(self.torch.backends.cudnn.benchmark)
        self.assertFalse(self.torch.backends.cuda.matmul.allow_tf32)
        self.torch.backends.cudnn.benchmark = True
        with self.assertRaisesRegex(RuntimeError, "Effective Torch settings"):
            verifyTorchPolicy(self.torch, self.policy)

    def test_unavailable_or_multiple_gpus_are_refused(self):
        """No inference starts if a lane has zero or multiple visible GPUs."""
        for count in (0, 2):
            self.torch.cuda.device_count = lambda: count
            self.torch.cuda.is_available = lambda: count > 0
            with patch.dict("sys.modules", {"torch": self.torch, "cv2": self.cv2}), \
                    patch.dict(os.environ, {"SLURM_CPUS_PER_TASK": "8"}), \
                    self.assertRaisesRegex(RuntimeError, "exactly one visible CUDA GPU"):
                initializeCuda(self.policy)


if __name__ == "__main__":
    unittest.main()
