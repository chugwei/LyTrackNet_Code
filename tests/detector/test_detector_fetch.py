"""scripts/fetch_third_party.py: where each repository comes from, the commit check, the skip, the cleanup,
and that git never reaches a repository that encloses the package."""
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from helpers import ROOT, THIRD_PARTY

SCRIPT = ROOT / "scripts" / "fetch_third_party.py"
pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not on PATH")
IDENTITY = dict(
    GIT_AUTHOR_NAME="test",
    GIT_AUTHOR_EMAIL="test@example.org",
    GIT_COMMITTER_NAME="test",
    GIT_COMMITTER_EMAIL="test@example.org",
)


def _git(*args, cwd, check=True):
    run = subprocess.run(
        ["git", *args], cwd=str(cwd), env=dict(os.environ, **IDENTITY), capture_output=True, text=True,
        encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL, timeout=120,
    )
    if check:
        assert run.returncode == 0, run.stderr
    return run


def _repo(path: Path, content: str) -> str:
    """A repository with one committed file; returns the commit."""
    path.mkdir(parents=True)
    _git("init", "-q", cwd=path)
    (path / "file.txt").write_text(content, encoding="utf-8")
    _git("add", "file.txt", cwd=path)
    _git("commit", "-q", "-m", content, cwd=path)
    return _git("rev-parse", "HEAD", cwd=path).stdout.strip()


@pytest.fixture
def fetch(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("fetch_third_party_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "THIRD_PARTY", tmp_path / "third_party")
    monkeypatch.delenv(module.MIRROR_ENV, raising=False)
    return module


def test_fetches_the_pinned_commit_then_skips(fetch, tmp_path, capsys):
    sha = _repo(tmp_path / "origin", "upstream")
    fetch.REPOSITORIES = {"FAKE": (str(tmp_path / "origin"), sha)}
    assert fetch.main([]) == 0
    assert f"FAKE: fetched from GitHub (network), commit {sha}" in capsys.readouterr().out
    dest = fetch.THIRD_PARTY / "FAKE"
    assert (dest / "file.txt").read_text(encoding="utf-8") == "upstream" and fetch.head_commit(dest) == sha
    (dest / "file.txt").write_text("changed on disk", encoding="utf-8")
    assert fetch.main([]) == 0
    assert "FAKE: skipped" in capsys.readouterr().out
    assert (dest / "file.txt").read_text(encoding="utf-8") == "changed on disk"  # a skipped repository is not touched


def test_falls_back_to_the_mirror_when_the_first_source_lacks_the_commit(fetch, tmp_path, capsys):
    sha = _repo(tmp_path / "mirror" / "FAKE", "from the mirror")
    _repo(tmp_path / "origin", "another history")
    fetch.REPOSITORIES = {"FAKE": (str(tmp_path / "origin"), sha)}
    assert fetch.main(["--mirror", str(tmp_path / "mirror")]) == 0
    out = capsys.readouterr().out
    assert "fetched from local mirror" in out and f"commit {sha}" in out and "GitHub" not in out
    assert (fetch.THIRD_PARTY / "FAKE" / "file.txt").read_text(encoding="utf-8") == "from the mirror"


def test_github_is_tried_before_a_mirror_that_lacks_the_commit(fetch, tmp_path, capsys):
    """A mirror without the commit is no reason to skip GitHub; both failures are reported in order."""
    _repo(tmp_path / "mirror" / "FAKE", "another history")
    _repo(tmp_path / "origin", "upstream")
    fetch.REPOSITORIES = {"FAKE": (str(tmp_path / "origin"), "0" * 40)}
    assert fetch.main(["--mirror", str(tmp_path / "mirror")]) == 1
    out = capsys.readouterr().out
    assert "FAILED" in out and out.index("GitHub (network)") < out.index("local mirror")
    assert not (fetch.THIRD_PARTY / "FAKE").exists()


def test_a_repository_at_another_commit_is_reported_and_left_alone(fetch, tmp_path, capsys):
    origin = tmp_path / "origin"
    first = _repo(origin, "first")
    (origin / "file.txt").write_text("second", encoding="utf-8")
    _git("commit", "-q", "-am", "second", cwd=origin)
    second = _git("rev-parse", "HEAD", cwd=origin).stdout.strip()
    dest = fetch.THIRD_PARTY / "FAKE"
    shutil.copytree(origin, dest)
    _git("checkout", "-q", "--detach", first, cwd=dest)  # an old checkout of the same repository
    fetch.REPOSITORIES = {"FAKE": (str(origin), second)}
    assert fetch.main([]) == 1
    assert "exists but is at" in capsys.readouterr().out and fetch.head_commit(dest) == first


def test_a_failed_fetch_leaves_no_directory_and_exits_non_zero(fetch, tmp_path, capsys):
    _repo(tmp_path / "origin", "upstream")
    fetch.REPOSITORIES = {"FAKE": (str(tmp_path / "origin"), "0" * 40)}
    assert fetch.main([]) == 1
    assert "FAILED" in capsys.readouterr().out
    assert not (fetch.THIRD_PARTY / "FAKE").exists()


def test_git_never_reaches_an_enclosing_repository(fetch, tmp_path, monkeypatch):
    """The package can sit inside somebody's repository. A fetch through the mirror must land in
    ``third_party/<name>`` only: the enclosing repository keeps its unborn branch, its empty index
    and its object store, and no file of the upstream repository appears in its working tree."""
    outer = tmp_path / "outer"
    outer.mkdir()
    _git("init", "-q", cwd=outer)
    (outer / "notes.txt").write_text("keep me", encoding="utf-8")
    before = sorted(path for path in (outer / ".git").rglob("*") if path.is_file())
    sha = _repo(tmp_path / "mirror" / "FAKE", "from the mirror")
    _repo(tmp_path / "origin", "another history")
    monkeypatch.setattr(fetch, "THIRD_PARTY", outer / "package" / "third_party")  # inside `outer`
    fetch.REPOSITORIES = {"FAKE": (str(tmp_path / "origin"), sha)}
    assert fetch.main(["--mirror", str(tmp_path / "mirror")]) == 0

    dest = fetch.THIRD_PARTY / "FAKE"
    assert fetch.head_commit(dest) == sha and (dest / ".git" / "shallow").is_file()
    assert _git("rev-parse", "HEAD", cwd=outer, check=False).returncode != 0  # still no commit
    assert _git("ls-files", cwd=outer).stdout.strip() == ""  # nothing staged
    assert sorted(path for path in (outer / ".git").rglob("*") if path.is_file()) == before
    assert sorted(path.name for path in outer.iterdir()) == [".git", "notes.txt", "package"]


def test_command_line_names_the_mirror_and_lists_what_happened():
    helped = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True, timeout=120)
    assert helped.returncode == 0 and "--mirror" in helped.stdout and "LYTRACK_THIRD_PARTY_MIRROR" in helped.stdout
    if all((THIRD_PARTY / name / ".git").is_dir() for name in ("EMCAD", "EMO")):  # fetched on this machine
        run = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True, timeout=120)
        assert run.returncode == 0 and run.stdout.count("skipped") == 2, run.stdout + run.stderr
