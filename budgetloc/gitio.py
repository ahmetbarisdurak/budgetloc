"""Read Python sources of a repository snapshot, either from a bare git clone at a commit
or from a plain directory on disk (used by the interactive demo)."""
from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

from .config import REPOS

SKIP_DIRS = {".git", ".hg", ".tox", ".venv", "venv", "node_modules", "__pycache__", "build", "dist", ".eggs"}


def repo_git_dir(repo: str) -> Path:
    return REPOS / (repo.replace("/", "__") + ".git")


def is_test_path(path: str) -> bool:
    """Heuristic test-file filter (tests are never the edit target of an issue fix)."""
    parts = path.split("/")
    base = parts[-1]
    if base.startswith("test_") or base.endswith("_test.py") or base == "conftest.py":
        return True
    if "tests" in parts[:-1]:
        return True
    if parts[0] == "testing" and len(parts) > 1:  # pytest keeps its own test-suite here
        return True
    return False


def list_py_files(git_dir: Path, commit: str) -> list[tuple[str, str]]:
    out = subprocess.run(
        ["git", "--git-dir", str(git_dir), "ls-tree", "-r", commit],
        capture_output=True, text=True, check=True,
    ).stdout
    files = []
    for line in out.splitlines():
        meta, path = line.split("\t", 1)
        mode, typ, sha = meta.split()
        if typ == "blob" and mode != "120000" and path.endswith(".py"):
            files.append((path, sha))
    return files


class BlobReader:
    """Persistent `git cat-file --batch` process."""

    def __init__(self, git_dir: Path):
        self.p = subprocess.Popen(
            ["git", "--git-dir", str(git_dir), "cat-file", "--batch"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )

    def read(self, sha: str) -> bytes:
        self.p.stdin.write(sha.encode() + b"\n")
        self.p.stdin.flush()
        header = self.p.stdout.readline().split()
        if len(header) < 3:
            raise KeyError(sha)
        size = int(header[2])
        data = self.p.stdout.read(size)
        self.p.stdout.read(1)
        return data

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=5)
        except Exception:
            self.p.kill()


def list_dir_files(root: Path) -> list[tuple[str, str, bytes]]:
    """(path, content-hash, bytes) for every .py file under a working directory."""
    out = []
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if d not in SKIP_DIRS and not d.startswith(".")]
        for fn in fns:
            if fn.endswith(".py"):
                p = Path(dp) / fn
                try:
                    b = p.read_bytes()
                except OSError:
                    continue
                out.append((str(p.relative_to(root)), hashlib.sha1(b).hexdigest(), b))
    return out
