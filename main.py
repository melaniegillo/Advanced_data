"""Run the whole project: the eight stage scripts in code/, in order.

Each stage is one file (code/01_load_data.py ... code/08_lookahead_check.py)
and can also be run on its own, e.g.  python code/04_evaluation.py
This file only runs them one after the other, each in a fresh Python process,
and stops at the first stage that fails.

    python main.py              # all stages (about 35 minutes)
    python main.py --from 04    # stage 04 and everything after it
    python main.py --only 05    # just stage 05
    python main.py --list       # show the stages
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"


def main():
    parser = argparse.ArgumentParser(description="Run the project stages in order.")
    parser.add_argument("--from", dest="start", help="first stage to run, e.g. 04")
    parser.add_argument("--only", help="run a single stage, e.g. 05")
    parser.add_argument("--list", action="store_true", help="list the stages and stop")
    args = parser.parse_args()

    # the stage scripts are the files whose name starts with a two-digit number
    stages = sorted(CODE.glob("[0-9][0-9]_*.py"))

    if args.list:
        for path in stages:
            print(path.name)
        return

    if args.only:
        stages = [p for p in stages if p.name.startswith(args.only)]
    elif args.start:
        stages = [p for p in stages if p.name[:2] >= args.start]
    if not stages:
        parser.error("no stage matches that number")

    for path in stages:
        print(f"\n===== {path.name} =====", flush=True)
        start = time.time()
        # same Python as this one, run from the project folder
        subprocess.run([sys.executable, str(path)], cwd=ROOT, check=True)
        print(f"===== {path.name} done in {time.time() - start:.0f} s =====", flush=True)


if __name__ == "__main__":
    main()
