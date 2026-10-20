"""Verify build-time cache validation without downloading Pylids weights."""

import contextlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import install_models
from pylidsPipeline.extraction import modelNames


class InstallModelsTests(unittest.TestCase):
    """Check checkpoint loading and rejection of incomplete existing caches."""

    @contextlib.contextmanager
    def model_dependencies(self):
        """Yield temporary cache and fake download/DeepLabCut dependencies."""
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            for model_name in modelNames.values():
                model_path = cache / "pylids" / model_name
                (model_path / "train").mkdir(parents=True)
                (model_path / "test").mkdir()
                (model_path / "config.yaml").touch()
                (model_path / "test" / "pose_cfg.yaml").touch()

            def load_config(config_path, **kwargs):
                """Return a minimal loader rooted at the requested model cache."""
                return SimpleNamespace(
                    project_cfg={"snapshotindex": -1},
                    model_cfg={"model": "test"},
                    model_folder=Path(config_path).parent / "train",
                    pose_task="bu",
                )

            download = Mock()
            loader = Mock(side_effect=load_config)
            dlc_utils = SimpleNamespace(
                parse_snapshot_index_for_analysis=Mock(return_value=(-1, None)),
                get_model_snapshots=Mock(
                    side_effect=lambda index, folder, task: [
                        SimpleNamespace(path=folder / "snapshot-best-110.pt"),
                    ],
                ),
                get_pose_inference_runner=Mock(),
            )
            modules = {
                "appdirs": SimpleNamespace(user_config_dir=lambda: str(cache)),
                "pylids": SimpleNamespace(
                    utils=SimpleNamespace(get_model_weights=download),
                ),
                "deeplabcut.pose_estimation_pytorch.apis": SimpleNamespace(utils=dlc_utils),
                "deeplabcut.pose_estimation_pytorch.data": SimpleNamespace(DLCLoader=loader),
            }
            with patch.dict("sys.modules", modules), patch("builtins.print"):
                yield cache, download, loader, dlc_utils

    def test_loads_runtime_models_and_checkpoints_on_cpu(self):
        """Both configured feature checkpoints are validated without a GPU."""
        with self.model_dependencies() as (cache, download, loader, utils):
            paths = install_models.install_models()

        self.assertEqual(
            paths, tuple(cache / "pylids" / name for name in modelNames.values()),
        )
        self.assertEqual(
            [call.kwargs["model"] for call in download.call_args_list],
            list(modelNames.values()),
        )
        for call in loader.call_args_list:
            self.assertEqual(call.kwargs, {"shuffle": 1, "trainset_index": 0})
        for call in utils.get_pose_inference_runner.call_args_list:
            self.assertEqual(call.kwargs["device"], "cpu")
            self.assertEqual(call.kwargs["batch_size"], 1)
            self.assertEqual(call.kwargs["snapshot_path"].name, "snapshot-best-110.pt")

    def test_incomplete_existing_cache_fails(self):
        """An existing directory alone is insufficient to accept a model cache."""
        for filename in ("config.yaml", "test/pose_cfg.yaml"):
            with self.subTest(filename=filename), self.model_dependencies() as dependencies:
                cache, _, _, utils = dependencies
                model_name = next(iter(modelNames.values()))
                (cache / "pylids" / model_name / filename).unlink()
                with self.assertRaisesRegex(RuntimeError, "missing"):
                    install_models.install_models()
                utils.get_pose_inference_runner.assert_not_called()

    def test_no_checkpoint_fails(self):
        """Configuration files alone cannot make a model installation succeed."""
        with self.model_dependencies() as (_, _, _, utils):
            utils.get_model_snapshots.side_effect = None
            utils.get_model_snapshots.return_value = []
            with self.assertRaisesRegex(RuntimeError, "no inference checkpoint"):
                install_models.install_models()

    def test_checkpoint_load_failure_propagates(self):
        """Corrupt or incompatible checkpoints stop the build."""
        with self.model_dependencies() as (_, _, _, utils):
            utils.get_pose_inference_runner.side_effect = ValueError("invalid weights")
            with self.assertRaisesRegex(ValueError, "invalid weights"):
                install_models.main()


if __name__ == "__main__":
    unittest.main()
