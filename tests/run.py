"""Every check with one command: lint, then the tests of `python -m unittest discover -s tests` in several processes.

Each process discovers the whole suite and then takes one test at a time from a shared queue. A class or module
with its own setup stays together. A test that reports no result is a failure.
"""
import argparse
from collections import Counter, deque
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import warnings

# Started first, in this order, so that no long test is left alone at the end.
SLOW = ("test_ppo.PPOTests.test_selection", "test_ppo.PPOTests.test_recurrent_selection", "test_training_state.",
        "test_team_model.", "test_simulator_invariants.", "test_ppo.", "test_vine.", "test_ceiling.")
RUFF = "0.6.9"  # the version GitHub runs
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
FAILED = ("ERROR", "FAIL", "UNEXPECTED SUCCESS")


# In each test process.

def _flatten(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from _flatten(item)
        else:
            yield item


def _together(test) -> str | None:
    """What has to run in one process with the test: its module, its class or nothing."""
    cls = type(test)
    module = sys.modules[cls.__module__]
    if hasattr(module, "setUpModule") or hasattr(module, "tearDownModule"):
        return cls.__module__
    if any(getattr(cls, name).__func__ is not getattr(unittest.TestCase, name).__func__
           for name in ("setUpClass", "tearDownClass")):
        return f"{cls.__module__}.{cls.__qualname__}"
    return None


class _Reporter(unittest.TestResult):
    """Sends every event of a test to the parent process as it happens."""

    def __init__(self, send, positions):
        super().__init__()
        self.send, self.positions, self.started = send, positions, 0.0

    def _event(self, event, test, **fields):
        test = getattr(test, "test_case", test)  # a skipped subtest
        sys.stdout.flush()
        sys.stderr.flush()
        self.send({"event": event, "test": self.positions.get(id(test)), "at": os.fstat(2).st_size, **fields})

    def _note(self, test, kind, text, name=None):
        self._event("note", test, kind=kind, text=text, name=str(name or test))

    def startTest(self, test):
        super().startTest(test)
        self.started = time.perf_counter()
        self._event("start", test)

    def stopTest(self, test):
        super().stopTest(test)
        self._event("stop", test, seconds=time.perf_counter() - self.started)

    def addError(self, test, err):
        super().addError(test, err)
        self._note(test, "ERROR", self.errors[-1][1])

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self._note(test, "FAIL", self.failures[-1][1])

    def addSubTest(self, test, subtest, err):
        super().addSubTest(test, subtest, err)
        if err is not None:
            failed = issubclass(err[0], test.failureException)
            self._note(test, "FAIL" if failed else "ERROR", (self.failures if failed else self.errors)[-1][1], subtest)

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self._note(test, "skip", reason)

    def addExpectedFailure(self, test, err):
        super().addExpectedFailure(test, err)
        self._note(test, "expected failure", "")

    def addUnexpectedSuccess(self, test):
        super().addUnexpectedSuccess(test)
        self._note(test, "UNEXPECTED SUCCESS", "")


def _work(tests: Path) -> None:
    # The pipes to the parent are moved aside; what the tests print goes to the log on standard error.
    requests, replies = os.fdopen(os.dup(0), encoding="utf-8"), os.fdopen(os.dup(1), "w", encoding="utf-8")
    nothing = os.open(os.devnull, os.O_RDWR)
    os.dup2(nothing, 0)
    os.dup2(2, 1)
    if hasattr(os, "register_at_fork"):  # a forked child must not keep the pipes open
        pipes = (requests.fileno(), replies.fileno())
        os.register_at_fork(after_in_child=lambda: [os.dup2(nothing, pipe) for pipe in pipes])
    sys.stdout.reconfigure(line_buffering=True)

    def send(message):
        replies.write(json.dumps(message) + "\n")
        replies.flush()

    # As `python -m unittest` from the root of the repository.
    sys.path[0] = str(tests.parent)
    sys.argv = ["python -m unittest"]
    if not sys.warnoptions:
        warnings.simplefilter("default")
    found = list(_flatten(unittest.defaultTestLoader.discover(str(tests))))
    positions = {id(test): position for position, test in enumerate(found)}
    send([[test.id(), _together(test)] for test in found])
    for line in requests:
        unittest.TestSuite([found[position] for position in json.loads(line)]).run(_Reporter(send, positions))
        send({"event": "end"})


# In the parent process.

class _Run:
    def __init__(self, command, env, root, verbose):
        self.command, self.env, self.root, self.verbose = command, env, root, verbose
        self.lock = threading.Lock()
        self.names = None  # the discovered tests, as the first process lists them
        self.queue = deque()
        self.done = {}  # position -> seconds
        self.notes = {}  # position -> [(kind, name, text)]
        self.output = {}  # position -> what a failed test printed
        self.problems = []  # (title, text) for what is not the result of one test

    def _share(self, listed):
        names = [name for name, _ in listed]
        with self.lock:
            if self.names is None:
                units = {}
                for position, (_, together) in enumerate(listed):
                    units.setdefault(position if together is None else together, []).append(position)
                rank = lambda unit: min((i for i, slow in enumerate(SLOW) if names[unit[0]].startswith(slow)),
                                        default=len(SLOW))
                self.names = names
                self.queue.extend(sorted(units.values(), key=rank))
            elif names != self.names:
                self.problems.append(("the test processes did not discover the same tests", ""))

    def serve(self, log_path: Path):
        """Keep one test process busy, and start another if it dies with tests still waiting."""
        while True:
            with open(log_path, "wb") as log_write, open(log_path, "rb") as log:
                process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                           stderr=log_write, env=self.env, cwd=self.root, encoding="utf-8")
                try:
                    died = self._feed(process, log)
                finally:
                    if process.poll() is None:
                        process.kill()
            with self.lock:
                if not died or not self.queue:
                    return

    def _feed(self, process, log) -> bool:
        def tail(start):
            log.seek(max(start, os.fstat(log.fileno()).st_size - 20000))
            return log.read().decode("utf-8", "replace")

        hello = process.stdout.readline()
        if not hello.endswith("\n"):
            code = process.wait()
            with self.lock:
                self.problems.append((f"a test process died while loading the tests (exit code {code})", tail(0)))
            return False
        self._share(json.loads(hello))
        while True:
            with self.lock:
                if not self.queue:
                    break
                unit = self.queue.popleft()
            running, start = None, os.fstat(log.fileno()).st_size
            try:
                process.stdin.write(json.dumps(unit) + "\n")
                process.stdin.flush()
            except BrokenPipeError:
                pass  # reported below, when there is no answer
            while True:
                line = process.stdout.readline()
                if not line.endswith("\n"):
                    code = process.wait()
                    where = self.names[running] if running is not None else f"the setup of {self.names[unit[0]]}"
                    with self.lock:
                        self.problems.append((f"a test process died (exit code {code}) in {where}", tail(start)))
                    return True
                event = json.loads(line)
                if event["event"] == "end":
                    break
                if event["event"] == "start":
                    running, start = event["test"], event["at"]
                with self.lock:
                    self._record(event, unit, log, start)
        process.stdin.close()
        try:
            code = process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            code = "none, it did not end"
        if code != 0:
            with self.lock:
                self.problems.append((f"a test process ended badly (exit code {code})", tail(0)))
        return False

    def _record(self, event, unit, log, start):
        position = event["test"]
        if event["event"] == "note":
            kind, name, text = event["kind"], event["name"], event["text"]
            if position is not None:
                self.notes.setdefault(position, []).append((kind, name, text))
            elif kind == "skip" and name.startswith("setUp"):  # "setUpClass (module.Class)": none of its tests starts
                prefix = name.split("(", 1)[1].rstrip(")") + "."
                for skipped in unit:
                    if self.names[skipped].startswith(prefix):
                        self.done[skipped] = 0.0
                        self.notes[skipped] = [("skip", self.names[skipped], text)]
            elif kind in FAILED:
                self.problems.append((f"{kind}: {name}", text))
        elif event["event"] == "stop":
            self.done[position] = event["seconds"]
            notes = self.notes.get(position, [])
            kinds = [kind for kind, _, _ in notes]
            if any(kind in FAILED for kind in kinds):
                log.seek(start)
                self.output[position] = log.read(event["at"] - start).decode("utf-8", "replace")
            if self.verbose:
                status = next((kind for kind in kinds if kind in FAILED), kinds[0] if kinds else "ok")
                reason = next((f" {text!r}" for kind, _, text in notes if kind == "skip" == status), "")
                print(f"{self.names[position]} ... {status}{reason} ({event['seconds']:.2f} s)", flush=True)
            else:
                mark = "F" if any(kind in FAILED for kind in kinds) else "s" if "skip" in kinds else "."
                print(mark, end="", flush=True)

    def report(self, seconds, jobs) -> bool:
        names = self.names or []
        failed = sorted(p for p, notes in self.notes.items() if any(kind in FAILED for kind, _, _ in notes))
        missing = [name for position, name in enumerate(names) if position not in self.done]
        print()
        for position in failed:
            for kind, name, text in self.notes[position]:
                if kind in FAILED:
                    print(f"\n{'=' * 70}\n{kind}: {name}\n{'-' * 70}\n{text}", end="")
            if self.output.get(position):
                print(f"--- printed by the test ---\n{self.output[position]}", end="")
        for title, text in self.problems:
            print(f"\n{'=' * 70}\n{title}\n{'-' * 70}\n{text}", end="")
        if missing:
            print(f"\n{'=' * 70}\nNOT RUN ({len(missing)}):", *missing, sep="\n  ")
        skips = Counter(text for notes in self.notes.values() for kind, _, text in notes if kind == "skip")
        if skips:
            print(f"\nSkipped ({sum(skips.values())}):")
            for reason, count in skips.most_common():
                print(f"  {count:4}  {reason}")
        if self.done:
            print("\nSlowest:")
            for position, took in sorted(self.done.items(), key=lambda item: -item[1])[:10]:
                print(f"  {took:6.1f} s  {names[position]}")
        print(f"\nRan {len(self.done)} of {len(names)} discovered tests in {seconds:.1f} s with {jobs} processes.")
        return bool(names) and not (failed or missing or self.problems)


def _lint(root: Path) -> bool:
    command = [shutil.which("ruff")] if shutil.which("ruff") else (
        [sys.executable, "-m", "ruff"] if find_spec("ruff") else None)
    if command is None:
        print(f"Lint: NOT RUN, ruff is not installed (GitHub runs ruff {RUFF}).", flush=True)
        return True
    version = subprocess.run([*command, "--version"], capture_output=True, text=True).stdout.split()[-1:]
    note = "" if version == [RUFF] else f" (GitHub runs {RUFF})"
    print(f"Lint: ruff {' '.join(version)}{note}", flush=True)
    return subprocess.run([*command, "check", "."], cwd=root).returncode == 0


def main(argv=None) -> int:
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=int, default=min(cpus, 6), help="test processes (default: %(default)s)")
    parser.add_argument("--without-torch", action="store_true", help="make PyTorch impossible to import")
    parser.add_argument("-v", "--verbose", action="store_true", help="one line per test")
    parser.add_argument("--tests", type=Path, default=Path(__file__).parent, help=argparse.SUPPRESS)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    tests = args.tests.resolve()
    if args.worker:
        _work(tests)
        return 0

    lint_passed = _lint(tests.parent)
    started = time.perf_counter()
    with tempfile.TemporaryDirectory() as temporary:
        env = {**os.environ, **dict.fromkeys(THREADS, "1")}
        if args.without_torch:  # sitecustomize reaches the processes that the tests start too
            Path(temporary, "sitecustomize.py").write_text("import sys\nsys.modules['torch'] = None\n")
            env["PYTHONPATH"] = os.pathsep.join(filter(None, [temporary, env.get("PYTHONPATH")]))
        command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--tests", str(tests)]
        run = _Run(command, env, tests.parent, args.verbose)
        threads = [threading.Thread(target=run.serve, args=(Path(temporary, f"{job}.log"),), daemon=True)
                   for job in range(args.jobs)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        passed = run.report(time.perf_counter() - started, args.jobs)
    if not lint_passed:
        print("Lint failed (above).")
    print("OK" if passed and lint_passed else "FAILED")
    return 0 if passed and lint_passed else 1


if __name__ == "__main__":
    sys.exit(main())
