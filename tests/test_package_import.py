import json
import os
import subprocess
import sys
import unittest
from pathlib import Path


class PackageImportTests(unittest.TestCase):
    def test_openblas_default_respects_thread_settings(self):
        names = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")
        command = [sys.executable, "-c",
                   "import json, os, sys, pandion; "
                   "assert sys.modules.get('torch') is None; "
                   "print(json.dumps([os.environ.get(name) for name in sys.argv[1:]]))", *names]
        clean = {key: value for key, value in os.environ.items() if key not in names}
        for provided, expected in (({}, ["1", None]),
                                   ({names[0]: "3"}, ["3", None]),
                                   ({names[1]: "2"}, [None, "2"]),
                                   ({names[0]: "3", names[1]: "2"}, ["3", "2"])):
            with self.subTest(provided=provided):
                result = subprocess.check_output(command, cwd=Path(__file__).resolve().parents[1],
                                                 env={**clean, **provided}, text=True)
                self.assertEqual(json.loads(result), expected)
