"""Run independent training recipes concurrently, with one state file per seed."""

import argparse
import os
from pathlib import Path
import signal
import subprocess


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path, help="existing training script that accepts one seed")
    parser.add_argument("runs", metavar="SEED:WORKERS", nargs="+")
    args = parser.parse_args()
    output = os.environ.get("OUT")
    if not output:
        parser.error("set OUT to the training output directory")
    if not args.recipe.is_file():
        parser.error("recipe must be an existing file")

    workers_by_seed = {}
    for pair in args.runs:
        try:
            seed, workers = map(int, pair.split(":"))
        except ValueError:
            parser.error(f"expected SEED:WORKERS, got {pair!r}")
        if seed < 0 or workers < 2 or seed in workers_by_seed:
            parser.error("give each nonnegative seed once and assign at least two rollout workers to it")
        workers_by_seed[seed] = workers

    children = []

    def stop(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        for seed, workers in workers_by_seed.items():
            state = Path(output) / f"seed{seed}.state"
            env = dict(os.environ, WORKERS=str(workers), STATE=str(state))
            child = subprocess.Popen(["sh", str(args.recipe), str(seed)], env=env, start_new_session=True)
            children.append(child)
        status = [child.wait() for child in children]
        return int(any(status))
    finally:
        for child in children:
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for child in children:
            child.wait()


if __name__ == "__main__":
    raise SystemExit(main())
