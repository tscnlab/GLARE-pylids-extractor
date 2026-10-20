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
            (cache / "pylids" / "weights_index.txt").write_text(
                "pytorch-eyelid-v1,https://figshare.com/ndownloader/files/123?private_link=eyelid-key\n"
                "pytorch-pupil-v1,https://figshare.com/ndownloader/files/456?private_link=pupil-key\n",
                encoding="utf-8",
            )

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
            legacy_path_resolver = Mock(
                side_effect=ValueError(
                    "Could not find a shuffle with trainingset fraction 0.99 and index 1"
                ),
            )
            dlc_utils = SimpleNamespace(
                return_train_network_path=Mock(),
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
                    utils=SimpleNamespace(
                        get_model_weights=download,
                        deeplabcut=SimpleNamespace(
                            return_train_network_path=legacy_path_resolver,
                        ),
                    ),
                ),
                "deeplabcut.pose_estimation_pytorch.apis": SimpleNamespace(utils=dlc_utils),
                "deeplabcut.pose_estimation_pytorch.data": SimpleNamespace(DLCLoader=loader),
            }
            with patch.dict("sys.modules", modules), patch("builtins.print"):
                yield cache, download, loader, dlc_utils

    def test_uses_direct_download_urls_and_preserves_private_links(self):
        """The workaround keeps model IDs and access keys and leaves other URLs alone."""
        with self.model_dependencies() as (cache, download, _, _):
            index_path = cache / "pylids" / "weights_index.txt"
            original = index_path.read_text(encoding="utf-8")
            other_model = "other,https://example.org/model.zip?token=keep\n"
            index_path.write_text(original + other_model, encoding="utf-8")

            def check_index(model):
                """Assert the corrected index is in place before any download."""
                contents = index_path.read_text(encoding="utf-8")
                self.assertIn(
                    "https://ndownloader.figshare.com/files/123?private_link=eyelid-key",
                    contents,
                )
                self.assertIn(
                    "https://ndownloader.figshare.com/files/456?private_link=pupil-key",
                    contents,
                )
                self.assertIn(other_model, contents)
                self.assertNotIn("https://figshare.com/ndownloader/", contents)

            download.side_effect = check_index
            install_models.install_models()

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

    def test_pretrained_setup_uses_pytorch_paths_without_shuffle_metadata(self):
        """Model setup bypasses engine inference and restores DLC's generic resolver."""
        with self.model_dependencies() as (_, download, _, utils):
            from pylids import utils as pylids_utils

            generic_resolver = pylids_utils.deeplabcut.return_train_network_path

            def setup_model(model):
                """Reproduce Pylids' path lookup after extracting an archive."""
                pylids_utils.deeplabcut.return_train_network_path(
                    f"{model}/config.yaml", shuffle=1,
                )

            download.side_effect = setup_model
            install_models.install_models()

            generic_resolver.assert_not_called()
            self.assertIs(
                pylids_utils.deeplabcut.return_train_network_path, generic_resolver,
            )
            self.assertEqual(
                [call.args[0] for call in utils.return_train_network_path.call_args_list],
                [f"{name}/config.yaml" for name in modelNames.values()],
            )
            for call in utils.return_train_network_path.call_args_list:
                self.assertEqual(call.kwargs, {"shuffle": 1})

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
