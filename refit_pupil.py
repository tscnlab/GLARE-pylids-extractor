"""Refit archived pupil exports at another keypoint cutoff without models or videos."""

import argparse
import json
from pathlib import Path

from pylidsPipeline.pupil import defaultPupilKeypointCutoff
from pylidsPipeline.refitting import refitPupilExports


def main(arguments=None):
    """Read a pupil bundle/cohort root and write separate, provenance-linked outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-folder", type=Path, required=True,
                        help="One pupil bundle or a root containing participant exports.")
    parser.add_argument("--output-folder", type=Path, required=True,
                        help="New output root, separate from the input folder.")
    parser.add_argument("--pupil-keypoint-cutoff", type=float, default=defaultPupilKeypointCutoff)
    parser.add_argument("--require-release", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args(arguments)
    results = refitPupilExports(args.input_folder, args.output_folder,
                               pupilKeypointCutoff=args.pupil_keypoint_cutoff,
                               requireRelease=args.require_release,
                               progress=not args.no_progress)
    print(json.dumps({"refitted_exports": results}, indent=2))
    return results


if __name__ == "__main__":
    main()
