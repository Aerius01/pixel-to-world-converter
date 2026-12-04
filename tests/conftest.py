"""Shared fixtures: the sample-data folder (D10)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

SAMPLE_DATA_ENV = "PTW_SAMPLE_DATA"
DEFAULT_RELATIVE_TO_REPO = Path("..") / "01-Marlin-Tracking" / "matt-data" / "Moderndataset_stat_mob"


def _main_checkout() -> Path:
    """Main checkout of this repository, also when the tests run from a git worktree."""
    here = Path(__file__).resolve().parent
    try:
        common_dir = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"], cwd=here, check=True, capture_output=True, text=True
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError) as error:
        pytest.fail(
            f"Could not locate the main checkout to find the sample data ({error!r}). "
            f"Set {SAMPLE_DATA_ENV} to the Moderndataset_stat_mob folder.",
            pytrace=False,
        )
    return (here / common_dir).resolve().parent


def _resolve_sample_data() -> Path:
    configured = os.environ.get(SAMPLE_DATA_ENV)
    if configured:
        return Path(configured).expanduser().resolve()
    return (_main_checkout() / DEFAULT_RELATIVE_TO_REPO).resolve()


@pytest.fixture(scope="session")
def sample_data_dir() -> Path:
    """Read-only sample-data folder; fails (does not skip) when it is missing."""
    path = _resolve_sample_data()
    if not (path / "corrected_flight_logs").is_dir():
        pytest.fail(
            f"Sample data not found at {path} (expected a corrected_flight_logs/ folder there). "
            f"Set {SAMPLE_DATA_ENV} to the Moderndataset_stat_mob folder or run without '-m data'.",
            pytrace=False,
        )
    return path
