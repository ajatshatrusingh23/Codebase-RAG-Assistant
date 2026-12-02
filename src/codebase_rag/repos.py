"""Git checkouts and file discovery for indexed repositories."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .chunking import detect_language

GIT_TIMEOUT_SECONDS = 600
_SHORTHAND = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_REF = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_./-]{0,199}$")


class RepoError(Exception):
    """A repository URL, ref or git operation failed."""


@dataclass(frozen=True)
class SourceFile:
    path: str
    language: str
    text: str
    sha256: str
    line_count: int


def normalize_repo_url(url: str, allow_local: bool = False) -> tuple[str, str]:
    """Return (clone URL, display name). Accepts https URLs and GitHub 'owner/name' shorthand."""
    url = url.strip()
    if _SHORTHAND.match(url):
        url = f"https://github.com/{url}"
    if url.startswith("https://"):
        trimmed = url.rstrip("/")
        trimmed = trimmed.removesuffix(".git")
        parts = trimmed.split("/")
        if len(parts) < 5 or not parts[3] or not parts[4]:
            raise RepoError(f"not a repository URL: {url}")
        return trimmed, f"{parts[3]}/{parts[4]}"
    if allow_local:
        path = Path(url.removeprefix("file://")).expanduser().resolve()
        if (path / ".git").exists():
            return str(path), path.name
    raise RepoError("use an https:// repository URL, e.g. https://github.com/psf/requests")


def validate_ref(ref: str) -> str:
    if ref and not _REF.match(ref):
        raise RepoError(f"invalid git ref: {ref!r}")
    return ref


def _git(*args: str, cwd: Path) -> str:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_LFS_SKIP_SMUDGE": "1"}
    try:
        result = subprocess.run(
            ["git", *args], cwd=cwd, env=env, capture_output=True, text=True,
            timeout=GIT_TIMEOUT_SECONDS, check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RepoError(f"git {args[0]} timed out") from exc
    if result.returncode != 0:
        raise RepoError(f"git {args[0]} failed: {result.stderr.strip()[-500:]}")
    return result.stdout


def checkout(url: str, ref: str, dest: Path) -> str:
    """Fetch `ref` (branch, tag or commit; '' = default branch) into dest and return its commit.

    Uses a shallow fetch into a persistent working copy, so re-indexing downloads only
    the new commit instead of the whole history.
    """
    validate_ref(ref)
    if not (dest / ".git").exists():
        dest.mkdir(parents=True, exist_ok=True)
        _git("init", "--quiet", cwd=dest)
        _git("remote", "add", "origin", url, cwd=dest)
    else:
        _git("remote", "set-url", "origin", url, cwd=dest)
    _git("fetch", "--quiet", "--depth", "1", "--no-tags", "origin", ref or "HEAD", cwd=dest)
    _git("checkout", "--quiet", "--force", "--detach", "FETCH_HEAD", cwd=dest)
    return _git("rev-parse", "HEAD", cwd=dest).strip()


def collect_files(root: Path, max_bytes: int) -> list[SourceFile]:
    """Tracked text files worth indexing. Skips binaries, symlinks, lockfiles and huge files."""
    files: list[SourceFile] = []
    for rel in sorted(p for p in _git("ls-files", "-z", cwd=root).split("\0") if p):
        language = detect_language(rel)
        if language is None:
            continue
        full = root / rel
        # Never follow symlinks: a repository could point one at a file outside the checkout.
        if full.is_symlink() or not full.is_file() or full.stat().st_size > max_bytes:
            continue
        data = full.read_bytes()
        if b"\0" in data:
            continue
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            continue
        files.append(
            SourceFile(
                path=rel,
                language=language,
                text=text,
                sha256=hashlib.sha256(data).hexdigest(),
                line_count=len(text.splitlines()),
            )
        )
    return files
