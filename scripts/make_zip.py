"""Build the source archive of the code package.

    python scripts/make_zip.py --out LyTrackNet_Code.zip [--verify DIR] [--root DIR]

``lytrack/``, ``third_party/`` (only Deep-OC-SORT, TrackEval and its README.md), ``configs/``, ``tests/``,
``scripts/``, ``examples/`` and ``docs/`` are collected together with the root files
``run_pipeline.py``, ``requirements.txt``, ``pyproject.toml``, ``README.md`` and ``.gitignore``,
below a single top-level directory ``LyTrackNet_Code/``.  Caches, virtual environments, model
weights and everything below ``runs/`` or ``.git/`` are left out.

Two checks run on the files that go into the archive; the exit code is non-zero when one fails.

Hash check
    No file may have the SHA-256 of a file of the EMCAD or EMO repositories: their licences do not
    allow redistribution.  The clones are read from the directory named by the environment variable
    ``LYTRACK_THIRD_PARTY_MIRROR`` (the mirror root with ``EMCAD/`` and ``EMO/`` below it, or one of
    the two clones).  Without the variable the check prints ``skipped``.  Empty files are not
    compared: they hold no code and upstream repositories share them.
Path scan
    No text file may contain an absolute path of a developer machine: a Windows drive path, a
    POSIX home directory, or a user-profile variable.  Every hit is listed with its line.  The
    patterns are written so that they do not match this file itself.

``--verify DIR`` extracts the archive below ``DIR`` (into a new numbered sub-directory when ``DIR``
is not empty; nothing there is deleted) and runs ``scripts/run_smoke.py`` in the extracted package
with the current interpreter.  When that script is absent the smoke run is skipped and not counted
as a failure; otherwise the exit code is the one of the smoke run.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

TOP_LEVEL = "LyTrackNet_Code"
DIRECTORIES = ("lytrack", "third_party", "configs", "tests", "scripts", "examples", "docs")
ROOT_FILES = ("run_pipeline.py", "requirements.txt", "pyproject.toml", "README.md", ".gitignore")
THIRD_PARTY_KEEP = ("Deep-OC-SORT", "TrackEval")
THIRD_PARTY_FILES = ("README.md",)  # directly below third_party/: the table of licences and sources
UPSTREAM_CLONES = ("EMCAD", "EMO")
EXCLUDED_DIRS = {"__pycache__", ".pytest_cache", "runs", ".venv", ".git"}
# .cache: label caches that ultralytics writes next to a dataset's labels; they are pickles holding
# the absolute paths of the machine that trained, and being binary they would escape the path scan.
EXCLUDED_SUFFIXES = (".pyc", ".pt", ".pth", ".onnx", ".cache")
MIRROR_VARIABLE = "LYTRACK_THIRD_PARTY_MIRROR"

# A drive letter that starts a token (not the "p" of a scheme such as http, not a "/:u:/" share link,
# not part of a URL path), or a file URL with a drive; POSIX home directories and the user-profile
# variable.  The character classes keep the literal markers out of this source file, which is
# scanned as well.
PATTERNS = {
    "windows drive path": re.compile(r"(?<![A-Za-z0-9_/\\:])[A-Za-z]:[\\/]|file:/{1,3}[A-Za-z]:[\\/]", re.IGNORECASE),
    "home directory": re.compile(r"(?<![A-Za-z0-9_.\-:/])/ho[m]e/", re.IGNORECASE),
    "user directory": re.compile(r"(?<![A-Za-z0-9_.\-:/])/Us[e]rs/", re.IGNORECASE),
    "user profile variable": re.compile(r"[%]USER[P]ROFILE[%]", re.IGNORECASE),
}


@dataclass
class Finding:
    file: str        # archive name
    line: int        # 1-based line number
    kind: str        # which pattern
    text: str        # the offending line


def collect_files(root) -> List[Tuple[str, Path]]:
    """ ``(archive name, path)`` of every file that goes into the archive, sorted by name."""
    root = Path(root)
    files: List[Tuple[str, Path]] = []
    for name in DIRECTORIES:
        base = root / name
        if not base.is_dir():
            continue
        for path in base.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(root)
            parts = relative.parts
            if any(part in EXCLUDED_DIRS for part in parts[:-1]):
                continue
            if parts[0] == "third_party" and parts[1] not in THIRD_PARTY_KEEP + THIRD_PARTY_FILES:
                continue
            if path.suffix.lower() in EXCLUDED_SUFFIXES:
                continue
            files.append((relative.as_posix(), path))
    for name in ROOT_FILES:
        if (root / name).is_file():
            files.append((name, root / name))
    return sorted(files)


def file_hash(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def upstream_hashes(mirror) -> Dict[str, str]:
    """ ``{sha256: clone-relative path}`` of the non-empty files of the EMCAD and EMO clones below ``mirror``."""
    mirror = Path(mirror)
    clones = [candidate for candidate in (mirror / name for name in UPSTREAM_CLONES) if candidate.is_dir()]
    if mirror.name in UPSTREAM_CLONES and mirror.is_dir():
        clones.append(mirror)
    hashes: Dict[str, str] = {}
    for clone in clones:
        for path in sorted(clone.rglob("*")):
            if path.is_file() and path.stat().st_size and ".git" not in path.relative_to(clone).parts:
                hashes.setdefault(file_hash(path), (clone.name / path.relative_to(clone)).as_posix())
    return hashes


def is_text(data: bytes) -> bool:
    """Files without a NUL byte in their first 64 KiB are treated as text."""
    return b"\0" not in data[: 64 << 10]


def scan_text(archive_name: str, text: str) -> List[Finding]:
    """Every line of ``text`` that holds a marker of a machine-specific path."""
    findings: List[Finding] = []
    for number, line in enumerate(text.splitlines(), start=1):
        for kind, pattern in PATTERNS.items():
            match = pattern.search(line)
            if match:
                findings.append(Finding(archive_name, number, kind, line.strip()[:160]))
                break
    return findings


def build(root, zip_path, mirror: Optional[str] = None, stream=None) -> Tuple[List[Finding], List[Tuple[str, str]], str, int, int]:
    """Write the archive and run both checks.

    Returns ``(path findings, files identical to EMCAD or EMO as (archive name, upstream file),
    hash check status, number of files, uncompressed bytes)``.  The status starts with ``ok``,
    ``skipped`` or ``failed``.
    """
    stream = stream or sys.stdout
    root, zip_path = Path(root), Path(zip_path)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    files = collect_files(root)
    for name in DIRECTORIES + ROOT_FILES:
        if not (root / name).exists():
            print(f"warning: {name} is missing and not packaged", file=stream)

    reference: Dict[str, str] = {}
    if mirror:
        reference = upstream_hashes(mirror)
    findings: List[Finding] = []
    leaked: List[Tuple[str, str]] = []
    total = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, path in files:
            data = path.read_bytes()
            total += len(data)
            archive.writestr(f"{TOP_LEVEL}/{name}", data)
            if is_text(data):
                findings.extend(scan_text(name, data.decode("utf-8", errors="replace")))
            if reference and hashlib.sha256(data).hexdigest() in reference:
                leaked.append((name, reference[hashlib.sha256(data).hexdigest()]))
    if not mirror:
        status = "skipped"
        detail = f"{MIRROR_VARIABLE} is not set"
    elif not reference:
        status = "skipped"
        detail = f"{mirror} holds no EMCAD or EMO clone"
    else:
        status = "failed" if leaked else "ok"
        detail = f"{len(reference)} upstream files compared, {len(leaked)} identical"
    return findings, leaked, f"{status} ({detail})", len(files), total


def safe_extract(zip_path, directory) -> Path:
    """Extract the archive into a new or empty ``directory``; returns the directory actually used.

    A non-empty ``directory`` gets a new numbered sub-directory (``verify_001``, ``verify_002``, ...)
    so that nothing already there is touched.  Members escaping the target are refused.
    """
    directory = Path(directory)
    target = directory
    if directory.exists() and any(directory.iterdir()):
        index = 1
        while (directory / f"verify_{index:03d}").exists():
            index += 1
        target = directory / f"verify_{index:03d}"
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            parts = Path(member.filename).parts
            if Path(member.filename).is_absolute() or ".." in parts or member.filename.startswith(("/", "\\")):
                raise ValueError(f"refusing to extract {member.filename!r}: it leaves the target directory")
        archive.extractall(target)
    return target


def verify(zip_path, directory, stream=None) -> int:
    """Extract the archive below ``directory`` and run the smoke script; returns its exit code."""
    stream = stream or sys.stdout
    target = safe_extract(zip_path, directory)
    root = target / TOP_LEVEL
    print(f"extracted to {root}", file=stream)
    smoke = root / "scripts" / "run_smoke.py"
    if not smoke.exists():
        print("scripts/run_smoke.py is not in the archive; smoke run skipped", file=stream)
        return 0
    completed = subprocess.run([sys.executable, str(smoke)], cwd=str(root))
    return completed.returncode


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="zip file to write")
    parser.add_argument("--verify", metavar="DIR", help="extract below DIR and run scripts/run_smoke.py there")
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]), help="package root (default: the parent of scripts/)")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    zip_path = Path(args.out)
    findings, leaked, hash_status, count, total = build(args.root, zip_path, os.environ.get(MIRROR_VARIABLE))
    print(f"{zip_path}: {count} files, {total / 1e6:.2f} MB uncompressed, {zip_path.stat().st_size / 1e6:.2f} MB zipped")
    print(f"hash check: {hash_status}")
    for name, upstream in leaked:
        print(f"  identical to {upstream}: {name}")
    print(f"path scan: {'failed' if findings else 'ok'} ({len(findings)} finding{'s' if len(findings) != 1 else ''})")
    for finding in findings:
        print(f"  {finding.file}:{finding.line}: [{finding.kind}] {finding.text}")
    failed = bool(findings) or hash_status.startswith("failed")
    code = 1 if failed else 0
    if args.verify and not failed:
        code = verify(zip_path, args.verify)
    elif args.verify:
        print("verify: not run because a check failed")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
