"""Offline tests for CSIRO ZIP range acquisition."""

from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from pandion import annaburroo


class AnnaburrooTests(unittest.TestCase):
    @contextmanager
    def mock_archive(self, *, corrupt=False):
        data = BytesIO()
        with ZipFile(data, "w") as archive:
            for name in annaburroo.MEMBERS.values():
                archive.writestr(name, b"FireID,Speed\n1,2\n")
        raw = data.getvalue()
        if corrupt:
            raw = raw.replace(b"1,2\n", b"1,3\n", 1)

        def read_range(specification):
            if specification.startswith("-"):
                start, end = max(0, len(raw) - int(specification[1:])), len(raw) - 1
            else:
                start, end = map(int, specification.split("-"))
            return raw[start:end + 1], start

        with patch.object(annaburroo, "_range", side_effect=read_range):
            yield

    def test_rejects_bad_member_crc_before_writing(self):
        with TemporaryDirectory() as directory, self.mock_archive(corrupt=True):
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "CRC-32"):
                annaburroo.fetch_tables(root)
            self.assertEqual(list(root.iterdir()), [])

    def test_rejects_valid_zip_with_unpinned_table(self):
        with TemporaryDirectory() as directory, self.mock_archive():
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                annaburroo.fetch_tables(root)
            self.assertEqual(list(root.iterdir()), [])

    def test_rejects_shifted_response_for_explicit_and_suffix_ranges(self):
        for request, start, end, size in (("4-7", 5, 8, 4), ("-4", 15, 18, 4), ("4-7", 4, 8, 5)):
            def run(command, **kwargs):
                Path(command[command.index("--dump-header") + 1]).write_text(
                    f"HTTP/1.1 206 Partial Content\nContent-Range: bytes {start}-{end}/20\n"
                )
                Path(command[command.index("--output") + 1]).write_bytes(b"x" * size)
                return subprocess.CompletedProcess(command, 0)

            with self.subTest(request=request, start=start, end=end), patch.object(
                annaburroo, "ARCHIVE_SIZE", 20
            ), patch.object(annaburroo.subprocess, "run", side_effect=run):
                with self.assertRaisesRegex(ValueError, "requested range"):
                    annaburroo._range(request)

    def test_range_has_curl_and_subprocess_timeouts(self):
        timeout = subprocess.TimeoutExpired("curl", 60)
        with patch.object(annaburroo.subprocess, "run", side_effect=timeout) as run:
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                annaburroo._range("4-7")
        command = run.call_args.args[0]
        connect = int(command[command.index("--connect-timeout") + 1])
        maximum = int(command[command.index("--max-time") + 1])
        self.assertLess(connect, maximum)
        self.assertLess(maximum, run.call_args.kwargs["timeout"])
