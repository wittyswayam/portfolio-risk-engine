"""Guard against processing data whose identity could not be verified.

`scripts/build_dataset.py` writes a marker file next to the processed CSVs when it was told to accept ZIPs
that do not match the expected hashes (`--allow-unverified-data`). Every loader calls `require_verified`,
so such data cannot silently enter the research pipeline: the explicit opt-in is the environment variable
PORTFOLIO_ENGINE_ALLOW_UNVERIFIED=1. A later fully verified build removes the marker.
"""
from __future__ import annotations

import os
from pathlib import Path

UNVERIFIED_MARKER = "UNVERIFIED_DATA.txt"
OVERRIDE_ENV = "PORTFOLIO_ENGINE_ALLOW_UNVERIFIED"


class UnverifiedDataError(RuntimeError):
    """The processed data were built from files that do not match the expected SHA-256 hashes."""


def require_verified(processed_dir: str | Path) -> None:
    marker = Path(processed_dir) / UNVERIFIED_MARKER
    if marker.exists() and os.environ.get(OVERRIDE_ENV) != "1":
        raise UnverifiedDataError(
            f"{processed_dir} was built from files that do NOT match data/expected_manifest.json "
            f"(see {marker.name}). Published results cannot be reproduced from them. To use them anyway, "
            f"set {OVERRIDE_ENV}=1 explicitly; to remove the condition, download the expected vintage and "
            f"re-run scripts/build_dataset.py.")
