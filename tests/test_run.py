"""tests/run.py loses no test: each case runs it on a small invented suite."""
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from textwrap import dedent
import unittest

RUNNER = Path(__file__).resolve().with_name("run.py")


class RunnerTests(unittest.TestCase):
    def run_suite(self, *options, **files):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "tests").mkdir()
        for name, source in files.items():
            (self.root / "tests" / f"{name}.py").write_text(dedent(source), encoding="utf-8")
        return subprocess.run([sys.executable, str(RUNNER), "--tests", str(self.root / "tests"), "--jobs", "2", *options],
                              capture_output=True, text=True, timeout=120)

    def assert_counts(self, result, ran, discovered):
        self.assertIn(f"Ran {ran} of {discovered} discovered tests", result.stdout)

    def test_runs_what_discovery_runs_and_reports_failures_and_skips(self):
        result = self.run_suite(test_some="""
            import unittest

            class Some(unittest.TestCase):
                def test_passes(self):
                    pass

                def test_fails(self):
                    print("printed before failing")
                    self.assertEqual(1, 2)

                def test_subtests(self):
                    for value in (1, 2):
                        with self.subTest(value=value):
                            self.assertEqual(value, 1)

                @unittest.skip("no data here")
                def test_skipped(self):
                    pass
        """)
        serial = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests"], cwd=self.root,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assert_counts(result, 4, re.search(r"Ran (\d+) tests", serial.stderr)[1])
        for text in ("AssertionError: 1 != 2", "printed before failing", "(value=2)", "Skipped (1)", "no data here",
                     "Slowest:", "FAILED"):
            self.assertIn(text, result.stdout)

    def test_success_and_skips_alone_exit_zero(self):
        result = self.run_suite(test_some="""
            import unittest

            class Some(unittest.TestCase):
                def test_passes(self):
                    pass

            class Absent(unittest.TestCase):
                @classmethod
                def setUpClass(cls):
                    raise unittest.SkipTest("class without its file")

                def test_one(self):
                    pass

                def test_two(self):
                    pass
        """, test_whole="""
            import unittest
            raise unittest.SkipTest("module without its package")
        """)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assert_counts(result, 4, 4)
        self.assertIn("Skipped (3)", result.stdout)

    def test_an_import_error_is_a_failure(self):
        result = self.run_suite(test_broken="import no_such_module_here\n")
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("no_such_module_here", result.stdout)

    def test_a_process_that_dies_is_a_failure_and_the_other_tests_still_run(self):
        result = self.run_suite("--jobs", "1", test_dies="""
            import os
            import unittest

            class Dies(unittest.TestCase):
                @classmethod
                def setUpClass(cls):
                    pass

                def test_a(self):
                    os._exit(3)

                def test_b(self):
                    pass
        """, test_other="""
            import unittest

            class Other(unittest.TestCase):
                def test_passes(self):
                    pass
        """)
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assert_counts(result, 1, 3)
        self.assertIn("died (exit code 3) in test_dies.Dies.test_a", result.stdout)
        self.assertRegex(result.stdout, r"NOT RUN \(2\):\n  test_dies.Dies.test_a\n  test_dies.Dies.test_b")

    def test_a_broken_class_setup_is_a_failure(self):
        result = self.run_suite(test_setup="""
            import unittest

            class Broken(unittest.TestCase):
                @classmethod
                def setUpClass(cls):
                    raise RuntimeError("no fixture")

                def test_one(self):
                    pass
        """)
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assert_counts(result, 0, 1)
        self.assertIn("RuntimeError: no fixture", result.stdout)

    def test_no_tests_is_a_failure(self):
        self.assertEqual(self.run_suite().returncode, 1)

    def test_setups_run_once_with_several_processes(self):
        result = self.run_suite("--jobs", "3", test_once="""
            from pathlib import Path
            import unittest

            def note(what):
                with open(Path(__file__).with_name("setups.txt"), "a") as log:
                    log.write(what + "\\n")

            class Shared(unittest.TestCase):
                @classmethod
                def setUpClass(cls):
                    note("class")

            for number in range(6):
                setattr(Shared, f"test_{number}", lambda self: None)
        """, test_module="""
            from test_once import note
            import unittest

            def setUpModule():
                note("module")

            class First(unittest.TestCase):
                def test_one(self):
                    pass

            class Second(unittest.TestCase):
                def test_two(self):
                    pass
        """)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assert_counts(result, 8, 8)
        self.assertEqual(sorted((self.root / "tests" / "setups.txt").read_text().split()), ["class", "module"])

    def test_without_torch_it_cannot_be_imported_even_by_a_started_process(self):
        result = self.run_suite("--without-torch", test_torch="""
            from importlib import import_module
            from importlib.util import find_spec
            import subprocess
            import sys
            import unittest

            class Torch(unittest.TestCase):
                def test_blocked(self):
                    self.assertIsNone(find_spec("torch"))
                    with self.assertRaises(ImportError):
                        import_module("torch")
                    child = subprocess.run([sys.executable, "-c", "import torch"], capture_output=True)
                    self.assertNotEqual(child.returncode, 0)
        """)
        self.assertEqual(result.returncode, 0, result.stdout)


if __name__ == "__main__":
    unittest.main()
