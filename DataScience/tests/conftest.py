import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import load_data  # noqa: E402


@pytest.fixture(scope="session")
def df():
    return load_data()
