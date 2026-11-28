"""Command line entry point for the controlled Phase 1 comparison."""

import argparse
import math
from pathlib import Path
import signal

from .training import INDIVIDUALS, TARGET, run_training, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--base", type=Path, default=Path("runs/phase1"))
    command = parser.add_subparsers(dest="command", required=True)
    train = command.add_parser("train")
    train.add_argument("individual", choices=INDIVIDUALS)
    train.add_argument("--steps", type=int, default=TARGET)
    train.add_argument("--seconds", type=float, default=900)
    train.add_argument("--resume", action="store_true")
    check = command.add_parser("verify")
    check.add_argument("individual", choices=INDIVIDUALS)
    command.add_parser("select")
    archive = command.add_parser("verify-archive")
    archive.add_argument("run", type=Path)
    args = parser.parse_args()
    if args.command == "select":
        from .selection import create
        create(args.base, args.data)
        return
    if args.command == "verify-archive":
        from .publication import verify_archive
        chain = verify_archive(args.run)
        print(f"Verified {len(chain)} public records through step {chain[-1]['step']} (metadata and samples)")
        return
    if args.command == "verify":
        chain = verify(args.base, args.individual, args.data)
        print(f"Verified {len(chain)} checkpoints through step {chain[-1][1]['step']}: {chain[-1][2]}")
        return
    if not (0 <= args.steps <= TARGET and math.isfinite(args.seconds) and args.seconds > 0):
        parser.error("Require 0–5000 updates and a positive finite time limit")
    received = None

    def stop(number, _frame):
        nonlocal received
        received = signal.Signals(number).name

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    result = run_training(args.data, args.base, args.individual, args.steps, args.seconds,
                          args.resume, stopping=lambda: received)
    print(f"Session complete: step {result['step']} ({result['reason']})")


if __name__ == "__main__":
    main()
