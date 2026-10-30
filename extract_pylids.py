"""Run reproducible eyelid and pupil extraction from Pupil Labs videos."""

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from pylidsPipeline.batch import extractDataFolders
from pylidsPipeline.pupil import defaultPupilKeypointCutoff


def buildParser():
    """Build and return the argument parser for the extraction script."""
    parser = argparse.ArgumentParser(
        description="Extract eyelid and pupil data from Pupil Labs eye videos."
    )
    parser.add_argument(
        "--data-folder",
        required=True,
        type=Path,
        nargs="+",
        help=(
            "One or more participant folders. With --recursive, each path is "
            "instead treated as a root containing participant folders."
        ),
    )
    parser.add_argument(
        "--output-folder",
        required=True,
        type=Path,
        help="Root folder where participant exports will be written.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help=(
            "Treat each data folder as a common root and use each first-level "
            "folder below it as a participant."
        ),
    )
    parser.add_argument(
        "--features",
        nargs="+",
        choices=("eyelid", "pupil"),
        default=("eyelid", "pupil"),
        help="Pylids features to extract (default: eyelid pupil).",
    )
    parser.add_argument(
        "--work-folder",
        type=Path,
        help=(
            "Folder for rotated or shortened analysis videos "
            "(default: <output-folder>/.pylids-work)."
        ),
    )
    parser.add_argument("--seed", type=int, default=20261022, help="Random seed for local inference (default: 20261022).")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--pupil-keypoint-cutoff", type=float, default=defaultPupilKeypointCutoff,
        help="Pupil keypoints must exceed this confidence to enter ellipse fitting (default: 0.3).",
    )
    parser.add_argument(
        "--test-duration-frames",
        type=int,
        help="Frames to analyze from the test start; default: all remaining frames.",
    )
    parser.add_argument(
        "--test-start-frame",
        type=int,
        default=0,
        help="Zero-based source frame where a short test starts (default: 0).",
    )
    parser.add_argument(
        "--require-release",
        action="store_true",
        help=(
            "Refuse to run unless the checkout is clean and HEAD has the tag "
            "matching the extractor version. Recommended for final exports."
        ),
    )
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main(arguments=None):
    """Parse optional arguments, run extraction, print JSON, and return results."""
    args = buildParser().parse_args(arguments)
    results = extractDataFolders(
        dataFolders=args.data_folder,
        outputFolder=args.output_folder,
        recursive=args.recursive,
        features=args.features,
        workFolder=args.work_folder,
        batchSize=args.batch_size,
        randomSeed=args.seed,
        testDurationFrames=args.test_duration_frames,
        testStartFrame=args.test_start_frame,
        progress=not args.no_progress,
        requireRelease=args.require_release,
        pupilKeypointCutoff=args.pupil_keypoint_cutoff,
    )
    print(json.dumps({"command": [sys.executable, *sys.argv], "exports": results}, indent=2))
    return results


if __name__ == "__main__":
    main()
