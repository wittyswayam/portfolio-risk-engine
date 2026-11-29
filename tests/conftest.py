from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixture_text():
    """Read a fixture file. Fixtures are SYNTHETIC: invented numbers in the layout of the Data Library
    CSV files (headers, table titles, annual blocks, footer). See tests/fixtures/README.md."""
    def _read(name: str) -> str:
        return (FIXTURES / name).read_text()
    return _read


@pytest.fixture(scope="session")
def config():
    return yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())["data"]
