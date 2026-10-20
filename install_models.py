"""Download and load the extractor's Pylids models during an image build."""

from pathlib import Path
from unittest.mock import patch


# Keep aligned with modelNames in pylidsPipeline/extraction.py. This installer
# stays independent of the extraction code so the image only needs this file.
MODEL_NAMES = ("pytorch-eyelid-v1", "pytorch-pupil-v1")


def _configure_download_urls(index_path: Path) -> None:
    """Use Figshare's file endpoint in the cached index, preserving access keys.

    The pinned Pylids index uses the website endpoint, which can return an
    empty HTTP 202 HTML response instead of a ZIP to non-browser clients.
    """
    contents = index_path.read_text(encoding="utf-8")
    updated = contents.replace(
        "https://figshare.com/ndownloader/files/",
        "https://ndownloader.figshare.com/files/",
    )
    if updated != contents:
        index_path.write_text(updated, encoding="utf-8")


def install_models() -> tuple[Path, ...]:
    """Install both configured Pylids models and return their cache directories.

    Downloads through Pylids so its DeepLabCut project paths are configured
    exactly as at runtime, then loads each selected checkpoint on CPU without
    a video or GPU. Missing artifacts and model-loading errors fail the build.
    On Linux, set XDG_CONFIG_HOME before running to select the image cache.
    """
    import appdirs
    from pylids import utils as pylids_utils
    from deeplabcut.pose_estimation_pytorch.apis import utils as dlc_utils
    from deeplabcut.pose_estimation_pytorch.data import DLCLoader

    cache_path = Path(appdirs.user_config_dir()) / "pylids"
    # Pylids creates this index on import; adjust it before its downloader runs.
    _configure_download_urls(cache_path / "weights_index.txt")
    installed_paths = []
    for model_name in MODEL_NAMES:
        print(f"Installing {model_name} on CPU", flush=True)
        # These pretrained PyTorch archives lack DLC's shuffle metadata.
        # Pylids calls the generic resolver without an engine; use the PyTorch
        # resolver just during setup, then restore the original DLC function.
        with patch.object(
            pylids_utils.deeplabcut,
            "return_train_network_path",
            dlc_utils.return_train_network_path,
        ):
            pylids_utils.get_model_weights(model=model_name)
        model_path = cache_path / model_name
        config_path = model_path / "config.yaml"
        if not config_path.is_file():
            raise RuntimeError(f"Model {model_name} is missing {config_path}")

        # Match analyze_videos' default shuffle and snapshot selection. Loading
        # the actual runner catches incomplete caches that Pylids would skip
        # merely because the model directory already exists.
        loader = DLCLoader(str(config_path), shuffle=1, trainset_index=0)
        pose_config = loader.model_folder.parent / "test" / "pose_cfg.yaml"
        if not pose_config.is_file():
            raise RuntimeError(f"Model {model_name} is missing {pose_config}")
        snapshot_index, _ = dlc_utils.parse_snapshot_index_for_analysis(
            loader.project_cfg, loader.model_cfg, None, None,
        )
        snapshots = dlc_utils.get_model_snapshots(
            snapshot_index, loader.model_folder, loader.pose_task,
        )
        if not snapshots:
            raise RuntimeError(f"Model {model_name} has no inference checkpoint")
        runner = dlc_utils.get_pose_inference_runner(
            model_config=loader.model_cfg,
            snapshot_path=snapshots[0].path,
            device="cpu",
            batch_size=1,
        )
        del runner

        installed_paths.append(model_path)
        print(f"Installed {model_name} in {model_path}", flush=True)

    return tuple(installed_paths)


def main() -> None:
    """Install every model required by the extractor's default features."""
    install_models()


if __name__ == "__main__":
    main()
