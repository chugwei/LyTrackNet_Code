"""Helpers shared by the test-suite."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
THIRD_PARTY = ROOT / "third_party"


def upstream_available(name: str) -> bool:
    """True when ``third_party/<name>`` has been fetched by ``scripts/fetch_third_party.py``."""
    return (THIRD_PARTY / name).is_dir()


def requires_upstream(name: str):
    """Skip a test when a fetched upstream repository is missing."""
    return pytest.mark.skipif(
        not upstream_available(name),
        reason=f"third_party/{name} not fetched; run scripts/fetch_third_party.py",
    )


def read_config(overrides=None):
    """Load the default configuration, optionally with ``a.b=value`` overrides."""
    from lytrack.config import load_config

    return load_config(ROOT / "configs" / "lytracknet.yaml", overrides)
