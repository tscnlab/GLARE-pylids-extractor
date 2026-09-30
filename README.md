# GLARE-pylids-extractor

Extract eyelid and pupil measurements from raw Pupil Labs `eye0.mp4` and
`eye1.mp4` videos with [Pylids](https://github.com/piecesofmindlab/pylids).
Every raw NPZ export is accompanied by machine-readable quality-control and
provenance files so results can be checked, moved, and reproduced.

The extractor searches participant folders recursively, rotates `eye0` by 180
degrees, and runs the eyelid model before the pupil model. CPU execution works
without a dedicated GPU; compatible GPUs can be used by the underlying
PyTorch/DeepLabCut stack.

## Requirements

- macOS, Linux, or Windows
- [uv](https://docs.astral.sh/uv/) 0.12.20 through 0.12.x
- FFmpeg available on `PATH`
- Internet access during the first installation and first model run

The Pylids/DeepLabCut stack is pinned to Python 3.10. The included
`.python-version` lets uv select or download a compatible interpreter.

Install FFmpeg with the normal package manager for your platform, for example:

| Platform | Typical installation |
| --- | --- |
| macOS with Homebrew | `brew install ffmpeg` |
| Ubuntu/Debian | `sudo apt-get install ffmpeg` |
| Windows | Install a shared FFmpeg build and add its `bin` folder to `PATH` |

Confirm the installation in a new terminal:

```bash
ffmpeg -version
```

From the repository folder, create the exact environment recorded in
`uv.lock`:

```bash
uv sync --locked
```

This environment is intentionally large because Pylids uses DeepLabCut and
PyTorch. Model weights are downloaded and cached on the first extraction.

## Input selection

Each participant must contain exactly one `eye0.mp4` and one `eye1.mp4`. The
files may be nested anywhere below the participant folder. Hidden files and
hidden directories are ignored.

One participant:

```bash
uv run --locked python extract_pylids.py --data-folder "/path/to/raw/300" --output-folder "/path/to/pylids_exports"
```

Several selected participants:

```bash
uv run --locked python extract_pylids.py --data-folder "/path/to/raw/300" "/path/to/raw/305" "/path/to/raw/312" --output-folder "/path/to/pylids_exports"
```

Every participant below a common root:

```bash
uv run --locked python extract_pylids.py --data-folder "/path/to/raw" --output-folder "/path/to/pylids_exports" --recursive
```

With `--recursive`, the first directory below each data root is the participant
ID. A layout such as
`raw/300/session/pupillometry/000/eye0.mp4` is therefore supported.

## Feature selection

Both models run by default. Select only one when needed:

```bash
uv run --locked python extract_pylids.py --data-folder "/path/to/raw/300" --output-folder "/path/to/pylids_exports" --features eyelid
```

```bash
uv run --locked python extract_pylids.py --data-folder "/path/to/raw/300" --output-folder "/path/to/pylids_exports" --features pupil
```

The pinned models are `pytorch-eyelid-v1` and `pytorch-pupil-v1`.

## Output and integrity checks

Each eye/model export is a three-file bundle:

```text
pylids_exports/
  300/
    eye0/
      eyelid/
        dlc_annotation.npz
        qc.json
        manifest.json
      pupil/
        dlc_annotation.npz
        qc.json
        manifest.json
    eye1/
      eyelid/
        dlc_annotation.npz
        qc.json
        manifest.json
      pupil/
        dlc_annotation.npz
        qc.json
        manifest.json
```

`qc.json` reports:

- structural integrity and consistent array frame counts;
- every array's shape, data type, and finite-value coverage;
- mean and median DLC confidence;
- frames below the documented confidence threshold;
- valid and invalid eyelid or pupil fit counts.

`integrity_status: "pass"` means the required arrays are present and
structurally consistent. `quality_status: "warning"` means the export is
readable but warrants inspection, for example because no valid fits were
produced.

`manifest.json` records the source-video hash, output hashes, model and package
versions and source revision, FFmpeg version, operating system, machine
architecture, video metadata, rotation, test duration, and extraction
settings. It also records the extractor version, exact Git commit and tags,
clean/dirty source fingerprint, and `uv.lock` SHA-256 hash. The raw source path
is not stored; only its file name and identity are recorded.

The NPZ and QC files are created in a staging directory and validated before
publication. The manifest is written last. A previous export is reused only
when all three files exist, their hashes match, and the source and settings are
identical. An incomplete, altered, or older-format export raises an error
instead of being silently accepted.

Replace a conflicting export explicitly:

```bash
uv run --locked python extract_pylids.py --data-folder "/path/to/raw/300" --output-folder "/path/to/pylids_exports" --overwrite
```

Existing NPZ-only exports from earlier releases need one `--overwrite` run to
receive QC and manifest files.

## Short validation runs

Analyze only the beginning of each video before committing to a full run:

```bash
uv run --locked python extract_pylids.py --data-folder "/path/to/raw/300" --output-folder "/path/to/test_exports" --test-duration-seconds 5 --overwrite
```

The duration limit and transformed-video hash are recorded in the manifest, so
a short test export cannot be mistaken for a full export. Short runs use source
file size and modification time rather than reading each multi-gigabyte source
in full just to hash it; the shortened analysis video is still hashed. Full
extractions hash each raw eye video once and reuse that hash across both models.

## Verified final extractions

Every export records an `extractor_release` block. It is sufficient to identify
the exact commit even during development, including a fingerprint of uncommitted
changes. For final research exports, use a clean, version-tagged checkout and
enable the release guard:

```bash
uv run --locked python extract_pylids.py --data-folder "/path/to/raw" --output-folder "/path/to/pylids_exports" --recursive --require-release
```

The guard runs before model loading and refuses an uncommitted, untagged, or
unlocked checkout. To prepare release 0.1.1 after committing and testing it:

```bash
git tag -a v0.1.1 -m "GLARE-pylids-extractor 0.1.1"
```

The tag must point at the same commit as `HEAD`. Publish that tag with the
repository or create the corresponding GitHub release. A verified manifest
then contains `release_id: "v0.1.1"`, `is_release: true`, the full commit hash,
and the lockfile hash. Keep `manifest.json` with every exported dataset.

## Work cache and performance

Rotated and shortened analysis videos are cached in
`<output-folder>/.pylids-work`. The cache records the source hash and transform
settings. Put it on fast local storage when the export destination is a network
volume:

```bash
uv run --locked python extract_pylids.py --data-folder "/path/to/raw/300" --output-folder "/network/exports" --work-folder "/local/pylids-work"
```

The default DLC batch size is 8. Reduce it on machines with limited memory:

```bash
uv run --locked python extract_pylids.py --data-folder "/path/to/raw/300" --output-folder "/path/to/pylids_exports" --batch-size 2
```

Do not run two processes that write the same participant, eye, and feature
folder simultaneously. Separate participants or output roots are safe to run
independently.

## Troubleshooting

- **FFmpeg not found:** open a new terminal after installation and verify
  `ffmpeg -version`.
- **Out of memory:** lower `--batch-size`; close other GPU-heavy applications;
  use CPU execution if required by the local DeepLabCut configuration.
- **First run appears slow:** importing DeepLabCut and downloading model
  weights can take several minutes.
- **Output conflict:** inspect the existing manifest and QC first, then use
  `--overwrite` only when replacement is intended.
- **Paths containing spaces:** quote paths as shown in the examples.

Show all script arguments:

```bash
uv run --locked python extract_pylids.py --help
```

## Python API

```python
from pylidsPipeline.batch import extractDataFolders

results = extractDataFolders(
    dataFolders=["/path/to/raw/300", "/path/to/raw/305"],
    outputFolder="/path/to/pylids_exports",
    features=("eyelid", "pupil"),
    overwrite=False,
    testDurationSeconds=None,
    requireRelease=True,
)
```

## Tests

```bash
uv run --locked python -m unittest discover -s tests -v
```

## Pylids reference

Biswas, A., Lescroart, M.D. A framework for generalizable neural networks for robust estimation of eyelids and pupils. Behav Res 56, 3959–3981 (2024). https://doi.org/10.3758/s13428-023-02266-3
