# Data documentation

All statements about file contents below were verified on the real files (by `scripts/inspect_raw.py` and
`results/data_validation_report.md`). Statements that are **not** verifiable from the files are marked as such.

> **The data files are not part of this repository.** The Kenneth French Data Library publishes no licence or
> redistribution terms (its pages carry only a copyright line: "Copyright Eugene F. Fama and Kenneth R. French"),
> and the downloaded files end with "Copyright 2026 Eugene F. Fama and Kenneth R. French". This project therefore
> does not redistribute them, nor processed copies, nor result files that contain the underlying return series.
> You download the files yourself from the official site with `scripts/download_data.py`; see the README, section
> "Data". This is a conservative choice; **the licensing question has not been legally resolved.**

## 1. Sources and provenance

Source: Kenneth R. French Data Library (Fama and French), Tuck School of Business at Dartmouth,
<https://mba.tuck.dartmouth.edu/pages/faculty/ken.French/data_library.html>.

| dataset key | original ZIP | bytes | SHA-256 |
|---|---|---|---|
| `ff5_2x3` | `F-F_Research_Data_5_Factors_2x3_CSV.zip` | 11,971 | `17d7a575e71d6764a70ddec3f8d887756c0eebf3a60f64d6ba95d2adde3fed26` |
| `momentum` | `F-F_Momentum_Factor_CSV.zip` | 5,603 | `27ed60e5b2caa9ea334a261cddfa864a9926f6bf45e9677c95dfd835c5abb315` |
| `portfolios_25_size_bm` | `25_Portfolios_5x5_CSV.zip` | 549,163 | `ec3a80f94edf98b730790e4fff4f30ed5f0a00494a665c20e15665f580e41557` |

Download URLs are in `configs/default.yaml`. The expected identity of each file (URL, bytes, SHA-256) is the
committed, hash-only `data/expected_manifest.json`. The downloader writes a local provenance record
`data/raw/manifest.json` (schema 2; not committed).

**Data vintage:** all three files state *"This file was created using the 202609 CRSP database"*, i.e. CRSP
vintage **202609** (data through September 2026). The Data Library rebuilds the full history at each update, so
past values can change between vintages; the hashes above pin the exact files used.

**Dates in the manifest.** `registered_on = 2026-11-22` is the date the files were supplied to and registered in
this project. The **original download date is unknown** (not provided, never inferred) and is recorded as `null`.
An earlier version of the manifest labelled the registration date `downloaded_on`; this was corrected (schema 2,
see `migrate_manifest` in `scripts/download_data.py`). The ZIP bytes and hashes were not affected.

The original ZIPs in `data/raw/` are never modified or overwritten; `scripts/download_data.py` refuses to do so.

**Build guard.** `scripts/build_dataset.py` also checks every ZIP against `data/expected_manifest.json` and refuses a
mismatch (or a file the downloader flagged as unverified) unless `--allow-unverified-data` is given; the override adds
a failing check to the report and writes `data/processed/UNVERIFIED_DATA.txt`, after which every loader refuses the
processed data unless `PORTFOLIO_ENGINE_ALLOW_UNVERIFIED=1` is set (`src/portfolio_engine/data/guard.py`).

**Verification and vintage drift.** The downloader refuses (does not install) any file whose SHA-256 differs from
`data/expected_manifest.json`. The Data Library is updated periodically and rebuilds the history each time, so a
download made after a later release will normally **not** match; in that case the published numbers cannot be
reproduced exactly. `--accept-unverified` keeps such a file (flagged in the local manifest); the pipeline's
vintage guards in `configs/default.yaml` and the exact-number tests will then fail and must be reviewed.
This repository has no way to confirm that the 202609 vintage remains downloadable.

## 2. Academic portfolios, not investable securities

The 25 size/book-to-market portfolios and the factor series are research constructs built by Fama and French from
CRSP/Compustat data. They are formed annually (June) with NYSE breakpoints, are value-weighted, are constructed with
hindsight on the full historical database, and carry no trading costs, taxes, shorting or capacity limits. They are
not directly investable securities. Backtest results on them describe the behaviour of portfolio-construction rules
on academic return series; any transaction cost used later is a stylised proxy.

## 3. File structure (verified)

Each ZIP holds one CSV made of blank-line separated blocks: free-text blocks (preamble, footer) and *table* blocks
(title lines, then a header line beginning with a comma, then data rows). Monthly tables use 6-digit `YYYYMM` date
tokens; annual tables use 4-digit `YYYY`. Missing data are documented as `-99.99` or `-999`.

| file | tables | monthly table used |
|---|---|---|
| FF5 | 1 monthly (lines 5-764), 1 annual | the only monthly table: `Mkt-RF, SMB, HML, RMW, CMA, RF`, 759 months |
| Momentum | 1 monthly (lines 14-1211), 1 annual | the only monthly table: `Mom`, 1,197 months |
| 25 portfolios | 8 monthly + 2 annual tables | **`Average Value Weighted Returns -- Monthly`** (lines 15-1219), 1,203 months, 25 columns |

The 25-portfolio file also holds equal-weighted returns, number of firms, average market cap and four
characteristic tables; none of these is used. The value-weighted monthly table is selected **by its exact title**,
never by position. The parser (`src/portfolio_engine/data/french.py`) is strict: it raises on a non-data line inside
a table, a table mixing monthly and annual rows, a wrong column count, a non-numeric cell, data-like rows outside any
table, or zero/multiple matches for a requested table. Annual tables and the copyright footer are never parsed
into the monthly datasets.

## 4. Units, missing values, dates, names

* **Units.** The source values are **percent**. The files do not state the unit in their text; this is
  established from the magnitudes of the values and from the Data Library page, which shows the same September 2026
  factor values. Treat as percent unless a source says otherwise. (Individual observations are deliberately not
  quoted in this repository.)
* **Conversion.** Processed datasets hold **decimal** returns = file value / 100, monthly simple returns, with
  excess-return construction (return minus `RF`) left to later phases. The original percent values are preserved
  in the original ZIPs; the validation pipeline re-reads every written CSV and checks that value x 100 equals the
  parsed file value (tolerance 1e-9). CSV values are written with 10 significant digits, which is lossless for
  these 4-decimal percentages.
* **Missing values.** `-99.99` and `-999` are replaced by `NaN`; nothing is imputed or dropped. In these files no
  such code occurs in any parsed table (counts in the validation report), and no NaN exists in any processed file.
  If a future vintage contained NaN, validation would fail rather than repair it.
* **Dates.** `YYYYMM` becomes the **month-end timestamp** of the return month (e.g. `196307` -> `1963-07-31`),
  index name `date`, ISO format in the CSVs.
* **Names.** All column names are kept exactly as in the files (only surrounding whitespace is trimmed): FF5 columns
  `Mkt-RF, SMB, HML, RMW, CMA, RF`; momentum `Mom`; the 25 portfolios `SMALL LoBM, ME1 BM2, ..., BIG HiBM`
  (size-major order, names contain spaces). Names with hyphens or spaces must be quoted or renamed inside regression
  formulas later; that renaming will be done at the point of use and documented there.
* **Return construction (from the Data Library page, not from the files).** Since the January 2025 data release the
  library computes monthly returns as compounded daily returns with dividends reinvested on ex-dates.

## 5. Processed datasets (`data/processed/`, generated locally, not committed)

| file | rows | range | columns |
|---|---|---|---|
| `ff5_2x3_full.csv` | 759 | 1963-07 .. 2026-09 | 6 |
| `momentum_full.csv` | 1,197 | 1927-01 .. 2026-09 | 1 |
| `portfolios_25_size_bm_full.csv` | 1,203 | 1926-07 .. 2026-09 | 25 |
| `ff5_2x3_aligned.csv` | 759 | 1963-07 .. 2026-09 | 6 |
| `momentum_aligned.csv` | 759 | 1963-07 .. 2026-09 | 1 |
| `portfolios_25_size_bm_aligned.csv` | 759 | 1963-07 .. 2026-09 | 25 |

The **full** files preserve every parsed month. The **aligned** files restrict all three datasets to the months
present in all of them (the intersection): July 1963 to September 2026, 759 months, no gaps. Months outside the
intersection (momentum: 438, portfolios: 444, all before July 1963) are reported, not hidden, and validation fails
if any month inside the aligned range were excluded. No values are filled or interpolated.

## 6. Notes on the data itself

* The full 25-portfolio history contains very large monthly moves in the early 1930s. They are as reported in the
  file and are kept; they fall outside the aligned sample. (Individual values are not quoted here.)
* `RF` equals zero in a number of months of the aligned sample. This is the reported value and is kept.

## 7. Regenerating everything from the original ZIPs

```
python scripts/download_data.py                        # verifies SHA-256; or --register-dir DIR (see script docstring)
python scripts/build_dataset.py                        # processed CSVs + results/data_validation_report.md
python -m pytest                                       # parser, validation, provenance, real-data tests
```

`build_dataset.py` first verifies each original ZIP against the local manifest SHA-256 (fatal on mismatch), then parses,
validates, aligns and writes. Outputs and report contain no timestamps and are reproduced byte for byte
(tested). Guard values for the expected vintage (column names, aligned range) live in `configs/default.yaml`; a
different vintage fails loudly and must be reviewed, not silently accepted.
