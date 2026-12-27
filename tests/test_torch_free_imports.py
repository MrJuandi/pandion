"""Commands that only read scenarios or fly rules start without PyTorch."""
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
MODULES = (
    "pandion.geographic_split", "pandion.environment_family", "pandion.terrain_acquire", "pandion.ignition_family",
    "pandion.multi_ignition_family", "pandion.workspace", "pandion.fleet_metrics",
    "experiments.rules.common", "experiments.rules.fly", "experiments.rules.limited", "experiments.rules.against_networks",
    "experiments.ceiling.search", "experiments.corrected-family.preflight", "experiments.corrected-family.assemble",
    "experiments.corrected-family.build", "experiments.corrected-family.check", "experiments.corrected-family.fly",
    "experiments.corrected-family.heights", "experiments.new-fires.inventory", "experiments.new-fires.corrected",
)
# A finder sees every attempt to import PyTorch, installed or not; run.py --without-torch leaves a None entry to drop.
CODE = """
import importlib, sys
sys.modules.pop("torch", None)
sys.path[:0] = ["experiments/corrected-family", "experiments/new-fires"]  # as when those scripts run by path
asked = []

class Finder:
    def find_spec(self, name, path=None, target=None):
        if name == "torch":
            asked.append(name)

sys.meta_path.insert(0, Finder())
for name in sys.argv[1:]:
    importlib.import_module(name)
    if asked or "torch" in sys.modules:
        sys.exit(f"{name} imports PyTorch")
"""


class TorchFreeImportTests(unittest.TestCase):
    def test_modules_import_without_torch(self):
        done = subprocess.run([sys.executable, "-c", CODE, *MODULES], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)


if __name__ == "__main__":
    unittest.main()
