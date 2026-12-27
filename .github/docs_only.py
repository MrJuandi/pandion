"""Print the Actions output for a change limited to Markdown files."""
import os
import re
import subprocess


def markdown_changes(changes: bytes) -> bool:
    if not changes or not changes.endswith(b"\0"):
        return False
    fields = iter(changes[:-1].split(b"\0"))
    for status in fields:
        if status in (b"A", b"M"):
            count = 1
        elif re.fullmatch(rb"R[0-9]{1,3}", status):
            count = 2
        else:
            return False
        if not all(next(fields, b"").endswith(b".md") for _ in range(count)):
            return False
    return True


def docs_only(before: str, after: str) -> bool:
    if any(not re.fullmatch(r"[0-9a-f]{40}", sha) or sha == "0" * 40 for sha in (before, after)):
        return False
    try:
        changes = subprocess.check_output(
            ["git", "diff", "--name-status", "-z", "--find-renames", "--no-ext-diff", before, after, "--"],
            stderr=subprocess.DEVNULL, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return markdown_changes(changes)


if __name__ == "__main__":
    chosen = docs_only(os.environ.get("BEFORE_SHA", ""), os.environ.get("GITHUB_SHA", ""))
    print("docs_only=" + ("true" if chosen else "false"))
