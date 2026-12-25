"""Check site extraction with synthetic files and isolated output."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


SOURCE = Path(__file__).resolve().parents[1] / "site" / "extract_episode.py"
SPEC = importlib.util.spec_from_file_location("extract_episode", SOURCE)
extract_episode = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(extract_episode)


class SiteExtractionTests(unittest.TestCase):
    def test_missing_replay_bundle_reports_the_input(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            viewer = root / "ordinary-page.html"
            viewer.write_text("<html><title>A static page</title></html>", encoding="utf-8")
            output = root / "data"
            with patch.object(extract_episode, "OUT", output):
                with self.assertRaisesRegex(SystemExit, "ordinary-page.html: no embedded replay bundle"):
                    extract_episode.main(viewer)
            self.assertFalse(output.exists())
