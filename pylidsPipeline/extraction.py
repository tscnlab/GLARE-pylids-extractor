from pathlib import Path


modelNames = {
    "eyelid": "pytorch-eyelid-v1",
    "pupil": "pytorch-pupil-v1",
}


def _loadPylids():
    import pylids

    return pylids


def extractOutput(
    analysisVideo,
    outputFolder,
    eyeId,
    feature,
    batchSize=8,
    overwrite=False,
):
    if feature not in modelNames:
        raise ValueError(f"Unknown Pylids feature: {feature}")
    if batchSize < 1:
        raise ValueError("batchSize must be at least one")

    outputFolder = Path(outputFolder).resolve()
    outputFile = outputFolder / "dlc_annotation.npz"
    if outputFile.is_file() and not overwrite:
        return {"output": str(outputFile), "reused": True}

    outputFolder.mkdir(parents=True, exist_ok=True)
    if overwrite:
        outputFile.unlink(missing_ok=True)

    pylids = _loadPylids()
    pylids.analyze_video(
        eye_vid=str(Path(analysisVideo).resolve()),
        model_name=modelNames[feature],
        batch_sz=batchSize,
        eye_id=int(eyeId.removeprefix("eye")),
        estimate_pupils=True,
        estimate_eyelids=True,
        dest_folder=str(outputFolder),
        save_dlc_output=False,
        save_vid=False,
        save_npz=True,
    )
    if not outputFile.is_file():
        raise RuntimeError(
            f"Pylids completed without creating the expected file: {outputFile}"
        )
    return {"output": str(outputFile), "reused": False}
