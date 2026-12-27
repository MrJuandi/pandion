"""Test the documentation lane against real Git trees."""
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / ".github" / "docs_only.py"
DOCS_ONLY = runpy.run_path(str(SCRIPT))["docs_only"]


class DocsOnlyTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.git("init", "-q")
        for name in ("old.md", "old.txt", "delete.md", "README.md"):
            (self.root / name).write_text(f"Content of {name}\n")
        self.before = self.commit()

    def git(self, *args):
        return subprocess.check_output(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args], cwd=self.root, text=True,
        ).strip()

    def commit(self):
        self.git("add", "-A")
        self.git("commit", "-qm", "fixture")
        return self.git("rev-parse", "HEAD")

    def classify(self, before, after):
        check = subprocess.check_output
        with patch("subprocess.check_output", side_effect=lambda *args, **kwargs: check(*args, cwd=self.root, **kwargs)):
            return DOCS_ONLY(before, after)

    def test_only_markdown_including_rename(self):
        self.git("mv", "old.md", "renamed doc.md")
        (self.root / "README.md").write_text("Edited Markdown\n")
        (self.root / "then\nmore.md").write_text("New Markdown\n")
        self.assertTrue(self.classify(self.before, self.commit()))

    def test_rename_from_non_markdown(self):
        self.git("mv", "old.txt", "renamed.md")
        self.assertFalse(self.classify(self.before, self.commit()))

    def test_rename_to_non_markdown(self):
        self.git("mv", "old.md", "renamed.txt")
        self.assertFalse(self.classify(self.before, self.commit()))

    def test_deletion(self):
        self.git("rm", "delete.md")
        self.assertFalse(self.classify(self.before, self.commit()))

    def test_mixed_change(self):
        (self.root / "README.md").write_text("Edited Markdown\n")
        (self.root / "code.py").write_text("pass\n")
        self.assertFalse(self.classify(self.before, self.commit()))

    def test_missing_before_and_empty_change(self):
        for before in ("", "0" * 40, "f" * 40, self.before):
            with self.subTest(before=before):
                self.assertFalse(self.classify(before, self.before))

    def test_decision_errors_run_everything(self):
        for error in (OSError(), subprocess.TimeoutExpired("git", 10)):
            with self.subTest(error=type(error)), patch("subprocess.check_output", side_effect=error):
                self.assertFalse(DOCS_ONLY(self.before, self.before))
