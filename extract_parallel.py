"""CLI used by run.sh to plan, supervise and audit production GPU extraction."""

import argparse
from pathlib import Path
import re

from pylidsPipeline.pupil import defaultPupilKeypointCutoff


def main(arguments=None):
    """Dispatch one launcher phase; return nonzero for failed or incomplete work."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-folder", type=Path, required=True)
    parser.add_argument("--run-id")
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("--data-folder", type=Path, required=True)
    plan.add_argument("--participants", nargs="+")
    plan.add_argument("--expected-participants", type=int)
    plan.add_argument("--max-participants", type=int,
                      help="Limit this attempt to the largest N inputs; a later resume can process the whole plan.")
    plan.add_argument("--gpus", nargs="+", required=True)
    plan.add_argument("--workers", type=int, default=4)
    plan.add_argument("--threads", type=int, default=8)
    plan.add_argument("--batch-size", type=int, default=8)
    plan.add_argument("--frames", type=int, default=0)
    plan.add_argument("--seed", type=int, default=20261022)
    plan.add_argument("--pupil-keypoint-cutoff", type=float, default=defaultPupilKeypointCutoff)
    plan.add_argument("--container-sha256", required=True)
    plan.add_argument("--resume", action="store_true")
    plan.add_argument("--require-release", action="store_true")
    for name in ("lane", "participant", "probe"):
        command = commands.add_parser(name)
        command.add_argument("--lane-index", type=int, required=True)
        if name != "probe":
            command.add_argument("--data-folder", type=Path, required=True)
            command.add_argument("--work-folder", type=Path, required=True)
        if name == "participant":
            command.add_argument("--participant", required=True)
    commands.add_parser("report")
    args = parser.parse_args(arguments)
    if args.command != "plan" and not re.fullmatch(r"run-[A-Za-z0-9-]+", args.run_id or ""):
        parser.error("A plain --run-id from the plan phase is required")
    from pylidsPipeline.production import planRun, probeGpu, reportRun, runLane, runParticipant

    if args.command == "plan":
        print(planRun(args))
        return 0
    if args.command == "lane":
        return runLane(args)
    if args.command == "probe":
        probeGpu(args)
    elif args.command == "participant":
        runParticipant(args)
    else:
        return reportRun(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
