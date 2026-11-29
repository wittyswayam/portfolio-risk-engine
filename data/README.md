# data/

This folder holds **no third-party data** in the repository.

| path | status |
|---|---|
| `expected_manifest.json` | committed: source URLs, byte sizes and SHA-256 hashes of the files used (no data) |
| `raw/` | local only (git-ignored): original Kenneth French ZIPs, written by `scripts/download_data.py` |
| `processed/` | local only (git-ignored): CSVs written by `scripts/build_dataset.py` |

Run `python scripts/download_data.py`, then `python scripts/build_dataset.py`. See the top-level README.
