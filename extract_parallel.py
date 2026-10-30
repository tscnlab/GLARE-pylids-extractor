"""Internal entry point for the one-node Slurm launcher; no resume or saved queue."""

import argparse
from pathlib import Path


def main(arguments=None):
    """Parse lane/participant settings and execute isolated production extraction."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("lane", "participant"))
    parser.add_argument("--data-folder", required=True, type=Path)
    parser.add_argument("--output-folder", required=True, type=Path)
    parser.add_argument("--log-folder", required=True, type=Path)
    parser.add_argument("--work-folder", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lane-index", type=int, default=0)
    parser.add_argument("--expected-participants", type=int, default=24)
    parser.add_argument("--participant")
    parser.add_argument("--expected-source")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261022)
    parser.add_argument("--pupil-keypoint-cutoff", type=float, default=0.3)
    parser.add_argument("--require-release", action="store_true")
    args = parser.parse_args(arguments)
    if args.workers < 1 or args.threads < 1 or args.batch_size < 1:
        parser.error("Workers, threads and batch size must be positive")
    if args.mode == "participant" and (not args.participant or not args.expected_source):
        parser.error("Participant mode needs --participant and --expected-source")
    from pylidsPipeline.production import runLane, runParticipant

    return runLane(args) if args.mode == "lane" else runParticipant(args)


if __name__ == "__main__":
    raise SystemExit(main())
