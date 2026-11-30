#!/usr/bin/env python3
"""Run an explicitly configured model training experiment."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rlvr_recovery.experiment import run_experiment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path,
                        help="JSON configuration; optional when --resume supplies the original run")
    parser.add_argument("--resume", type=Path,
                        help="Resume a run with committed orchestration state and unchanged code/config/environment")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--confirmatory", action="store_true",
                        help="Requires a matching frozen protocol and completed development gate")
    args = parser.parse_args()
    if args.config is None and args.resume is None:
        parser.error("provide --config for a new run, or --resume for an interrupted run")
    config_path = args.config or args.resume / "config.json"
    result = run_experiment(json.loads(config_path.read_text()), args.output, args.confirmatory,
                            resume_dir=args.resume)
    print(f"COMPLETED: {result.resolve()}")


if __name__ == "__main__":
    main()
