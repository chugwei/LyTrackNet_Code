"""Packaging rules of scripts/make_zip.py: what goes in, where it lands, and what is refused."""
import hashlib
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "make_zip.py"
sys.path.insert(0, str(ROOT / "scripts"))
import make_zip  # noqa: E402

# Markers of a machine-specific path, assembled so that this file passes the scan it tests.
DRIVE = "E" + ":/" + "somewhere/data"
DRIVE_BACKSLASH = "C" + ":" + chr(92) + "work" + chr(92) + "x.py"
FILE_URL = "file:///" + "D" + ":/x"
HOME = "/ho" + "me/alice/data"
USERS = "/Us" + "ers/bob"
PROFILE = "%" + "USER" + "PROFILE%" + "/x"


def run(*args, env=None):
    environment = dict(os.environ)
    environment.pop(make_zip.MIRROR_VARIABLE, None)
    environment.update(env or {})
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], cwd=str(ROOT), capture_output=True, text=True,
                          encoding="utf-8", errors="replace", env=environment)


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="")


def fake_root(tmp_path: Path) -> Path:
    """A package root holding one file of every kind that is kept and of every kind that is excluded."""
    root = tmp_path / "pkg"
    write(root / "lytrack" / "__init__.py", '"""package"""\n')
    write(root / "lytrack" / "data" / "synthetic.py", "VALUE = 1\n")
    write(root / "lytrack" / "__pycache__" / "x.cpython-313.pyc", "cache")
    write(root / "lytrack" / "old.pyc", "cache")
    write(root / "lytrack" / "weights.pt", "weights")
    write(root / "lytrack" / "deep" / "model.pth", "weights")
    write(root / "lytrack" / "net.onnx", "weights")
    write(root / "lytrack" / "runs" / "exp" / "log.txt", "run")
    write(root / ".venv" / "Lib" / "site.py", "venv")
    write(root / ".git" / "config", "git")
    write(root / ".pytest_cache" / "v" / "nodeids", "cache")
    write(root / "third_party" / "README.md", "licences\n")
    write(root / "third_party" / "Deep-OC-SORT" / "LICENSE.md", "MIT\n")
    write(root / "third_party" / "Deep-OC-SORT" / "tracker.py", "TRACKER = True\n")
    write(root / "third_party" / "TrackEval" / "LICENSE", "MIT\n")
    write(root / "third_party" / "TrackEval" / "eval.py", "EVAL = True\n")
    write(root / "third_party" / "EMCAD" / "lib" / "decoder.py", "CAB = 1\n")
    write(root / "third_party" / "EMO" / "model" / "emo.py", "IRMB = 1\n")
    write(root / "configs" / "lytracknet.yaml", "tracker:\n  metric: gaussian\n")
    write(root / "tests" / "test_x.py", "def test_x():\n    assert True\n")
    write(root / "scripts" / "make_zip.py", (ROOT / "scripts" / "make_zip.py").read_text(encoding="utf-8"))
    write(root / "examples" / "synthetic" / "paired" / "reference.csv", "tree,count\na,3\n")
    write(root / "examples" / "synthetic" / "detect" / "labels" / "train.cache", "label cache of the training run")
    write(root / "docs" / "NOTES.md", "# Provenance\n")
    for name in make_zip.ROOT_FILES:
        write(root / name, "content\n")
    write(root / "stray.txt", "not part of the package\n")
    return root


def names_of(zip_path: Path):
    with zipfile.ZipFile(zip_path) as archive:
        return archive.namelist()


def test_only_the_listed_sources_go_into_one_top_level_directory(tmp_path):
    root = fake_root(tmp_path)
    zip_path = tmp_path / "out" / "pkg.zip"
    result = run("--root", root, "--out", zip_path)
    assert result.returncode == 0, result.stdout + result.stderr
    names = names_of(zip_path)
    assert names and all(name.startswith("LyTrackNet_Code/") for name in names)
    inner = {name.split("/", 1)[1] for name in names}
    assert inner == {
        "lytrack/__init__.py", "lytrack/data/synthetic.py",
        "third_party/README.md",
        "third_party/Deep-OC-SORT/LICENSE.md", "third_party/Deep-OC-SORT/tracker.py",
        "third_party/TrackEval/LICENSE", "third_party/TrackEval/eval.py",
        "configs/lytracknet.yaml", "tests/test_x.py", "scripts/make_zip.py",
        "examples/synthetic/paired/reference.csv", "docs/NOTES.md",
        *make_zip.ROOT_FILES,
    }
    assert "stray.txt" not in inner and "LyTrackNet_Code/stray.txt" not in names
    forbidden = ("__pycache__", ".pyc", ".pt", ".pth", ".onnx", ".cache", "runs/", ".venv", ".git/", ".pytest_cache", "EMCAD", "EMO")
    assert not [name for name in names if any(token in name for token in forbidden)]
    assert f"{len(names)} files" in result.stdout and "path scan: ok" in result.stdout and "hash check: skipped" in result.stdout


def test_missing_root_files_are_reported_not_fatal(tmp_path):
    root = fake_root(tmp_path)
    (root / "README.md").unlink()
    result = run("--root", root, "--out", tmp_path / "p.zip")
    assert result.returncode == 0 and "README.md is missing" in result.stdout


@pytest.mark.parametrize("leak", [DRIVE, DRIVE_BACKSLASH, FILE_URL, HOME, USERS, PROFILE])
def test_machine_paths_fail_the_build(tmp_path, leak):
    root = fake_root(tmp_path)
    write(root / "docs" / "note.md", f"# Notes\n\nThe run used {leak} and finished.\n")
    result = run("--root", root, "--out", tmp_path / "p.zip")
    assert result.returncode != 0
    assert "path scan: failed (1 finding)" in result.stdout and "docs/note.md:3:" in result.stdout


def test_urls_and_code_are_not_paths(tmp_path):
    root = fake_root(tmp_path)
    write(root / "docs" / "links.md",
          "- https://github.com/JonathonLuiten/TrackEval\n"
          "- https://studentutsedu-my.sharepoint.com/:u:/g/personal/abc?e=1234\n"
          "- see https://pytorch.org/home/page\n"
          "- mailto:someone@example.org\n")
    write(root / "lytrack" / "syntax.py", "PAIRS = {'a': 1, 'b': 2}\nSLICE = values[1:]\nURL = 'https://host.tld/a:b/c'\n")
    result = run("--root", root, "--out", tmp_path / "p.zip")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "path scan: ok" in result.stdout


def test_own_files_pass_the_scan():
    """The packaging script, its tests and the data tools do not leak paths and do not match themselves."""
    files = [ROOT / "scripts" / "make_zip.py", *sorted((ROOT / "lytrack" / "data").glob("*.py")), *sorted((ROOT / "tests" / "data").glob("*.py"))]
    findings = []
    for path in files:
        findings.extend(make_zip.scan_text(path.name, path.read_text(encoding="utf-8")))
    assert findings == []


def test_identical_upstream_file_fails_the_hash_check(tmp_path):
    root = fake_root(tmp_path)
    mirror = tmp_path / "mirror"
    write(mirror / "EMCAD" / "lib" / "decoder.py", "class CAB:\n    pass\n")
    write(mirror / "EMCAD" / "lib" / "__init__.py", "")
    write(mirror / "EMO" / "model" / "emo.py", "class iRMB:\n    pass\n")
    write(mirror / "EMO" / ".git" / "objects" / "ab", "loose object")
    reference = make_zip.upstream_hashes(mirror)
    assert sorted(reference.values()) == ["EMCAD/lib/decoder.py", "EMO/model/emo.py"]       # empty and git files are skipped
    result = run("--root", root, "--out", tmp_path / "clean.zip", env={make_zip.MIRROR_VARIABLE: str(mirror)})
    assert result.returncode == 0 and "hash check: ok (2 upstream files compared, 0 identical)" in result.stdout

    write(root / "lytrack" / "decoder_copy.py", "class CAB:\n    pass\n")       # a byte-identical copy under another name
    result = run("--root", root, "--out", tmp_path / "dirty.zip", env={make_zip.MIRROR_VARIABLE: str(mirror)})
    assert result.returncode != 0
    assert "hash check: failed (2 upstream files compared, 1 identical)" in result.stdout
    assert "identical to EMCAD/lib/decoder.py: lytrack/decoder_copy.py" in result.stdout


def test_hash_check_is_skipped_without_the_variable(tmp_path):
    root = fake_root(tmp_path)
    write(root / "lytrack" / "decoder_copy.py", "class CAB:\n    pass\n")
    result = run("--root", root, "--out", tmp_path / "p.zip")
    assert result.returncode == 0 and "hash check: skipped" in result.stdout
    result = run("--root", root, "--out", tmp_path / "q.zip", env={make_zip.MIRROR_VARIABLE: str(tmp_path / "nowhere")})
    assert result.returncode == 0 and "skipped" in result.stdout and "no EMCAD or EMO clone" in result.stdout


def test_verify_skips_a_missing_smoke_script_and_keeps_existing_files(tmp_path):
    root = fake_root(tmp_path)
    zip_path = tmp_path / "pkg.zip"
    assert run("--root", root, "--out", zip_path).returncode == 0
    target = tmp_path / "verify"
    write(target / "keep.txt", "precious\n")
    result = run("--root", root, "--out", zip_path, "--verify", target)
    assert result.returncode == 0 and "smoke run skipped" in result.stdout
    assert (target / "keep.txt").read_text(encoding="utf-8") == "precious\n"
    first = target / "verify_001"
    assert (first / "LyTrackNet_Code" / "run_pipeline.py").exists() and not (target / "LyTrackNet_Code").exists()
    assert run("--root", root, "--out", zip_path, "--verify", target).returncode == 0
    assert (target / "verify_002" / "LyTrackNet_Code" / "README.md").exists() and (target / "keep.txt").exists()
    empty = tmp_path / "fresh"
    assert run("--root", root, "--out", zip_path, "--verify", empty).returncode == 0
    assert (empty / "LyTrackNet_Code" / ".gitignore").exists()


def test_verify_follows_the_exit_code_of_the_smoke_script(tmp_path):
    root = fake_root(tmp_path)
    write(root / "scripts" / "run_smoke.py", "import sys\nfrom pathlib import Path\nPath('ran.txt').write_text('ok')\nsys.exit(3)\n")
    zip_path = tmp_path / "pkg.zip"
    result = run("--root", root, "--out", zip_path, "--verify", tmp_path / "v")
    assert result.returncode == 3
    assert (tmp_path / "v" / "LyTrackNet_Code" / "ran.txt").exists()
    write(root / "scripts" / "run_smoke.py", "print('smoke ok')\n")
    result = run("--root", root, "--out", zip_path, "--verify", tmp_path / "v")
    assert result.returncode == 0 and "smoke ok" in result.stdout and (tmp_path / "v" / "verify_001").exists()


def test_verify_is_not_run_when_a_check_fails(tmp_path):
    root = fake_root(tmp_path)
    write(root / "scripts" / "run_smoke.py", "print('should not run')\n")
    write(root / "docs" / "note.md", f"path = {HOME}\n")
    result = run("--root", root, "--out", tmp_path / "p.zip", "--verify", tmp_path / "v")
    assert result.returncode != 0 and "verify: not run" in result.stdout and "should not run" not in result.stdout


def test_extraction_refuses_members_that_escape(tmp_path):
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as archive:
        archive.writestr("LyTrackNet_Code/../escaped.txt", "x")
    with pytest.raises(ValueError):
        make_zip.safe_extract(evil, tmp_path / "out")
    assert not (tmp_path / "escaped.txt").exists()


def test_zip_content_is_the_source(tmp_path):
    root = fake_root(tmp_path)
    zip_path = tmp_path / "pkg.zip"
    assert run("--root", root, "--out", zip_path).returncode == 0
    with zipfile.ZipFile(zip_path) as archive:
        assert archive.read("LyTrackNet_Code/third_party/Deep-OC-SORT/tracker.py") == b"TRACKER = True\n"
        assert archive.read("LyTrackNet_Code/.gitignore") == b"content\n"
        assert hashlib.sha256(archive.read("LyTrackNet_Code/scripts/make_zip.py")).hexdigest() == hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
