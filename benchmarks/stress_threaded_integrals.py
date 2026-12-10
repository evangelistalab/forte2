"""Repeat the first libint RHF water gradient in fresh Python processes."""

import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys


def water_gradient():
    import forte2

    system = forte2.System(
        xyz="O 0 0 0\nH 0 -0.757 0.587\nH 0 0.757 0.587",
        basis_set="cc-pvdz",
        auxiliary_basis_set="def2-universal-jkfit",
        integral_backend="libint2",
    )
    # Water has 37 auxiliary shells, enough for the parallel kernel at 12 threads.
    return forte2.RHF(charge=0)(system).gradient()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=2000)
    parser.add_argument("--threads", type=int, default=12)
    args = parser.parse_args()
    if min(args.runs, args.threads) < 1:
        parser.error("--runs and --threads must be positive")

    env = {**os.environ, "FORTE_NUM_THREADS_OVERRIDE": str(args.threads)}
    failures = 0
    for run in range(1, args.runs + 1):
        child = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
        )
        if child.returncode:
            failures += 1
            status = f"exit {child.returncode}"
            if child.returncode < 0:
                status = signal.Signals(-child.returncode).name
            print(f"Run {run}: {status}\n{child.stderr[-2000:]}", flush=True)
        if run % 100 == 0 or run == args.runs:
            print(f"{failures} abnormal exits in {run}/{args.runs} runs", flush=True)
    return int(failures != 0)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        water_gradient()
    else:
        sys.exit(main())
