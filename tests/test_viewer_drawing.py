"""The viewer's fire raster and number formats, which keep work between frames, give the same results as new ones."""
from pathlib import Path
import shutil
import subprocess
import unittest


@unittest.skipUnless(shutil.which("node"), "needs Node")
class ViewerDrawingTests(unittest.TestCase):
    def test_kept_work_changes_nothing(self):
        run = subprocess.run(["node", str(Path(__file__).with_name("viewer_drawing.cjs"))], capture_output=True, text=True, timeout=600)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)


if __name__ == "__main__":
    unittest.main()
