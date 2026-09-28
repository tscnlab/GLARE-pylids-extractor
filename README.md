# GLARE-pylids-extractor

Extract eyelid and pupil data from raw Pupil Labs `eye0.mp4` and `eye1.mp4`
videos. This standalone repository preserves the GLARE Pylids processing
behavior: `eye0` is rotated 180 degrees before analysis, and the eyelid model
runs before the pupil model.

There is deliberately no installed command-line executable. Run the Python
script directly.

## Installation with uv

Python 3.10, [uv](https://docs.astral.sh/uv/), and FFmpeg are required. The
Pylids/DLC stack is held to Python 3.10 for compatibility.

```bash
uv sync --locked
```

The project dependencies, including the pinned Pylids source revision, are in
`pyproject.toml`; exact transitive versions are recorded in `uv.lock`. The
first extraction can download the selected Pylids model weights.

FFmpeg performs the required `eye0` rotation and creates short test clips. On
macOS it can be installed with:

```bash
brew install ffmpeg
```

## Input selection

Each selected participant folder is searched recursively for exactly one
`eye0.mp4` and one `eye1.mp4`. Hidden files and hidden directories are ignored.

Run one participant:

```bash
uv run --locked python extract_pylids.py \
  --data-folder /path/to/raw/300 \
  --output-folder /path/to/pylids_exports
```

Run specific participants:

```bash
uv run --locked python extract_pylids.py \
  --data-folder /path/to/raw/300 /path/to/raw/305 /path/to/raw/312 \
  --output-folder /path/to/pylids_exports
```

Run every participant below one or more common roots by adding `--recursive`:

```bash
uv run --locked python extract_pylids.py \
  --data-folder /path/to/raw \
  --output-folder /path/to/pylids_exports \
  --recursive
```

In recursive-root mode, the first directory below each data folder is used as
the participant ID. Videos may be nested at any depth within that participant
folder, for example `300/session/pupillometry/000/eye0.mp4`.

## Feature selection

Both models run by default. Use `--features` to select just one:

```bash
# Eyelids only
uv run --locked python extract_pylids.py \
  --data-folder /path/to/raw/300 \
  --output-folder /path/to/pylids_exports \
  --features eyelid

# Pupils only
uv run --locked python extract_pylids.py \
  --data-folder /path/to/raw/300 \
  --output-folder /path/to/pylids_exports \
  --features pupil
```

The models are `pytorch-eyelid-v1` and `pytorch-pupil-v1`, matching the
original GLARE preprocessing pipeline.

## Output layout

Each Pylids model writes its raw NumPy export into an eye- and feature-specific
folder:

```text
pylids_exports/
  300/
    eye0/
      eyelid/
        dlc_annotation.npz
      pupil/
        dlc_annotation.npz
    eye1/
      eyelid/
        dlc_annotation.npz
      pupil/
        dlc_annotation.npz
```

Complete exports are skipped on later runs. Pass `--overwrite` to replace
them:

```bash
uv run --locked python extract_pylids.py \
  --data-folder /path/to/raw/300 \
  --output-folder /path/to/pylids_exports \
  --overwrite
```

Rotated and shortened analysis videos are cached under
`<output-folder>/.pylids-work`. Set `--work-folder` to place this cache on a
different disk. Matching cached videos are reused; `--overwrite` recreates
them.

## Short test runs

Use a short prefix to validate the installation and output before running full
videos:

```bash
uv run --locked python extract_pylids.py \
  --data-folder /path/to/raw/300 \
  --output-folder /path/to/test-pylids-exports \
  --test-duration-seconds 5 \
  --overwrite
```

## Other options

```text
--batch-size INTEGER   DLC inference batch size; default: 8
--no-progress          hide extractor progress messages
```

List every argument with:

```bash
uv run --locked python extract_pylids.py --help
```

The Python API is importable as well:

```python
from pylidsPipeline.batch import extractDataFolders

results = extractDataFolders(
    dataFolders=["/path/to/raw/300", "/path/to/raw/305"],
    outputFolder="/path/to/pylids_exports",
    features=("eyelid", "pupil"),
    overwrite=False,
    testDurationSeconds=None,
)
```

## Tests

The unit tests do not load the Pylids models:

```bash
uv run --locked python -m unittest discover -s tests -v
```
