#!/usr/bin/env python
"""Fetch the third-party repositories that the LyFocusDet detector imports.

EMCAD (the CAB, SAB, MSDC and MSCB blocks of MSCAM) and EMO (the iRMB block) are
not redistributed with this package: EMCAD is under the UT Austin Research
License and EMO ships no licence file. This script clones both, at the commits
pinned below, into ``third_party/<name>``.

Usage, from the package root::

    python scripts/fetch_third_party.py [--mirror DIR]

Each repository is fetched with a shallow fetch of the pinned commit. A proxy is
taken from the environment (``HTTPS_PROXY``), nothing is hard-coded. A local
mirror given by ``--mirror`` or by the environment variable
``LYTRACK_THIRD_PARTY_MIRROR`` is used at once when it holds the commit;
otherwise GitHub is tried first and the mirror when GitHub fails. The mirror
holds one clone (with a ``.git`` directory) per repository, named
``<mirror>/<name>``. A repository that is already present at the pinned commit is
skipped; one that is present at another commit is reported and nothing is
overwritten. The exit status is non-zero when any repository could not be
fetched at its pinned commit.

Running this script means that you accept the licence terms of EMCAD and EMO.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
THIRD_PARTY = PACKAGE_ROOT / "third_party"
MIRROR_ENV = "LYTRACK_THIRD_PARTY_MIRROR"
FETCH_TIMEOUT_S = 900

# name -> (upstream URL, pinned commit); see third_party/README.md
REPOSITORIES = {
    "EMCAD": ("https://github.com/SLDGroup/EMCAD", "26c9c31f731f749b62c5fe83f44376dac75f3aa8"),
    "EMO": ("https://github.com/zhangzjn/EMO", "27d9b40fea9c2a12a2fe7acc51032184852a99d8"),
}


class FetchError(RuntimeError):
    """A repository could not be fetched at its pinned commit."""


def _git_in(dest: Path, *args: str, timeout: float = FETCH_TIMEOUT_S) -> str:
    """Run ``git`` inside the repository at ``dest`` and return its standard output.

    Repository discovery stops at the parent of ``dest``, so a missing ``.git`` in
    ``dest`` is an error and can never make the command act on a repository that
    encloses the package. Raises :class:`FetchError` on failure.
    """
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0")
    env["GIT_CEILING_DIRECTORIES"] = str(dest.parent)
    # Automatic maintenance is switched off, and the output goes to files rather than
    # to pipes: a helper that git detaches would otherwise inherit the pipes and block
    # the read until it exits.
    command = ["git", "-c", "maintenance.auto=false", *args]
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        try:
            run = subprocess.run(
                command,
                cwd=str(dest),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                timeout=timeout,
            )
        except FileNotFoundError as error:
            raise FetchError("git was not found on PATH") from error
        except subprocess.TimeoutExpired as error:
            raise FetchError(f"git {args[0]} timed out after {timeout:.0f} s") from error
        out.seek(0)
        stdout = out.read().decode("utf-8", "replace")
        err.seek(0)
        stderr = err.read().decode("utf-8", "replace")
    if run.returncode != 0:
        detail = " ".join((stderr or stdout).split())[-300:]
        raise FetchError(f"git {args[0]} failed: {detail}")
    return stdout.strip()


def head_commit(path: Path) -> Optional[str]:
    """Commit that ``path`` is checked out at, or ``None`` when it is not a git work tree."""
    if not (path / ".git").exists():
        return None
    try:
        return _git_in(path, "rev-parse", "HEAD", timeout=60)
    except FetchError:
        return None


def _fetch_from(label: str, remote: str, commit: str, dest: Path, origin_url: str) -> str:
    """Shallow-fetch ``commit`` from ``remote`` into the fresh repository ``dest``; return a status line."""
    _git_in(dest, "init", "-q")
    _git_in(dest, "remote", "add", "origin", origin_url)
    top = _git_in(dest, "rev-parse", "--show-toplevel")
    if os.path.normcase(os.path.realpath(top)) != os.path.normcase(os.path.realpath(dest)):
        raise FetchError(f"{dest} is not the top level of a git work tree (got {top}); refusing to fetch")
    _git_in(dest, "fetch", "-q", "--depth", "1", remote, commit)
    _git_in(dest, "checkout", "-q", "--detach", "FETCH_HEAD")
    got = _git_in(dest, "rev-parse", "HEAD")
    if got != commit:
        raise FetchError(f"checked out {got}, expected {commit}")
    return f"fetched from {label}, commit {got}"


def _holds_commit(clone: Path, commit: str) -> bool:
    """Whether the repository at ``clone`` has ``commit`` in its object store."""
    if not (clone / ".git").exists():
        return False
    try:
        _git_in(clone, "cat-file", "-e", f"{commit}^{{commit}}", timeout=60)
    except FetchError:
        return False
    return True


def fetch_repository(name: str, url: str, commit: str, dest: Path, mirror: Optional[Path]) -> str:
    """Bring ``dest`` to ``commit``. Returns a status line; raises :class:`FetchError` on failure."""
    current = head_commit(dest)
    if current == commit:
        return f"skipped: {dest.name}/ is already at {commit}"
    if current is not None or dest.exists():
        raise FetchError(
            f"{dest} exists but is at {current or 'no commit'}; expected {commit}. "
            "Remove it (if you created it) and run again."
        )
    sources: List[Tuple[str, str]] = []
    local: Optional[Tuple[str, str]] = None
    if mirror is not None:
        local = (f"local mirror {mirror / name}", str(mirror / name))
        if _holds_commit(mirror / name, commit):
            sources.append(local)  # the commit is at hand: no wait for the network
    sources.append(("GitHub (network)", url))
    if local is not None and local not in sources:
        sources.append(local)
    failures: List[str] = []
    for label, remote in sources:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.mkdir()
        done = False
        try:
            status = _fetch_from(label, remote, commit, dest, url)
            done = True
            return status
        except FetchError as error:
            failures.append(f"{label}: {error}")
        finally:
            if not done:
                shutil.rmtree(dest, ignore_errors=True)  # the directory made just above; kept on success
    raise FetchError("; ".join(failures))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mirror", type=Path, default=None, help="directory with one clone per repository")
    args = parser.parse_args(argv)
    mirror = args.mirror or (Path(os.environ[MIRROR_ENV]) if os.environ.get(MIRROR_ENV) else None)

    failed: List[str] = []
    for name, (url, commit) in REPOSITORIES.items():
        try:
            status = fetch_repository(name, url, commit, THIRD_PARTY / name, mirror)
        except FetchError as error:
            failed.append(name)
            status = f"FAILED: {error}"
        print(f"{name}: {status}")
    if failed:
        print(f"Could not fetch: {', '.join(failed)}. Check the network/proxy or pass --mirror.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
