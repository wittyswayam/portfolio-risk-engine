# portfolio-risk-engine

Research code for **portfolio optimization, factor-regression attribution and cost-aware backtesting** on the
Kenneth French academic portfolios. It is a statistical-methods project, **not a trading system and not investment
advice**.

> **Read this first**
> * The 25 Size × Book-to-Market portfolios and the factor series are **academic research constructs**, built with
>   hindsight from CRSP/Compustat data. They are **not investable assets**. Every return in this repository is a
>   hypothetical result on those series.
> * Transaction costs are **stylised assumptions** (a uniform proportional cost of 0–100 bp per dollar traded per
>   side), not observed costs. There is no market impact, capacity limit, tax, financing or shorting model.
> * Nothing here shows that any strategy would have worked, or will work, in live trading.
> * **The Kenneth French data are not included.** You must download them yourself (see "Data"). The data licensing
>   question has **not** been legally resolved by this project.

## What it does

The pipeline has five phases. Each phase is documented in `docs/` (included in this download). The reports each phase produces are **not**
included: you generate them locally by running the pipeline, and they are written to `results/` (see "Reproduction").

| Phase | Content | Included documentation | Generated locally (not included) |
|---|---|---|---|
| 1–2 Data | Parse three Kenneth French CSV files (25 portfolios, FF5 2×3 factors, momentum), verify them against hashes, convert percent to decimals, align to a common sample (1963-07 to 2026-09, 759 months). Nothing is imputed. | [docs/data.md](docs/data.md) | `results/data_validation_report.md` |
| 3 Optimization | Rolling 120-month windows; sample and Ledoit-Wolf covariance; long-only, fully invested, 10% per-asset cap. Strategies: equal weight, minimum variance, mean-variance (λ = 2, 5, 10), risk parity. 640 formation dates (1973-06-30 to 2026-09-30), 639 realised months. | [docs/optimization.md](docs/optimization.md) | `results/optimizer_validation_report.md` |
| 4 Factor regressions | Frictionless returns `w_t' R_{t+1}`; CAPM, FF3-style (SMB/HML taken from the FF5 file), FF5 and FF5+Momentum regressions with Newey-West (Bartlett, L = 6) standard errors; Holm and Benjamini-Yekutieli multiplicity adjustments; exact factor-contribution reconciliation; an independent exact-arithmetic HAC reference. | [docs/factor_regression.md](docs/factor_regression.md) | `results/factor_regression_report.md`, `results/hac_validation_report.md` |
| 5 Backtesting | Drift-aware monthly accounting with turnover and proportional costs (0, 5, 10, 25, 50, 100 bp; baseline 10 bp); Sharpe, Sortino, drawdown and tracking-error metrics; market, buy-and-hold and cash benchmarks; stationary-bootstrap confidence intervals and a studentised paired Sharpe-difference test (Holm for the primary family, Benjamini-Yekutieli for the exploratory family); break-even cost scan; delayed-execution robustness. | [docs/backtest.md](docs/backtest.md) | `results/backtest_report.md`, `results/backtest_validation_report.md` |

Only the `docs/` files are linked because only they exist in this download. Paths under `results/` are shown as plain
code on purpose: those files do not exist until you run the scripts, and the same applies to such paths mentioned inside
`docs/`.

Four strategies are the designated headline (confirmatory) set: equal weight (EW), minimum variance with
Ledoit-Wolf (MinVar LW), mean-variance λ = 5 with Ledoit-Wolf (MV5 LW) and risk parity with Ledoit-Wolf (RP LW).
The other five are exploratory and reported as such.

## Results (and what they do not mean)

Numerical results are **not published in this release**. They are statistics computed from the Kenneth French data,
whose redistribution terms are unresolved (see `NOTICE`), so the generated reports and tables are not included.
Running the pipeline (see "Reproduction") writes them to `results/` on your machine:

* a data validation report (`data_validation_report.md`);
* Phase 4: regression coefficients with Newey-West standard errors, subperiod and lag sensitivities, factor
  contributions, multiplicity-adjusted tests and `factor_regression_report.md`;
* Phase 5: performance metrics gross and net of stylised costs, turnover, bootstrap confidence intervals,
  Sharpe-difference tests (Holm for the primary family, Benjamini-Yekutieli for the exploratory family), break-even
  cost scans, delayed-execution robustness and `backtest_report.md`;
* validation reports for the optimizers, the regression engine and the backtest engine.

Whatever the numbers turn out to be, they are statistics about a hindsight-built dataset under simplifying
assumptions. They are not evidence of a tradable edge, and tests with 639 monthly observations have limited power.

## Limitations

* Academic portfolios: formed with hindsight, annually reconstituted, value-weighted, with no internal trading
  costs, taxes, capacity limits or shorting. They cannot be bought.
* Costs are uniform proportional scenarios. Real costs vary over time and by asset, and would include spreads,
  impact and financing.
* Signal and execution are at the same month-end close (primary); delayed execution is exploratory only.
* In-sample, single historical path; one data vintage. Statistical tests have limited power at 639 monthly
  observations, and a failure to reject is not evidence of equivalence.
* The FF3-style model uses SMB/HML from the FF5 2×3 file, not the official FF3 dataset.
* Factor "contributions" are descriptive decompositions, not causal explanations.
* The frozen results are tied to CRSP vintage 202609. The Data Library is updated periodically, so a later download
  will normally differ and fail the hash check (see "Data").
* Tested on Python 3.13 with the pinned versions only (Python 3.12 is declared but untested).

## Repository structure

```
configs/default.yaml        data sources, expected vintage guards, optimization, regression and backtest settings
data/expected_manifest.json URLs, sizes and SHA-256 hashes of the expected data files (no data)
LICENSE, NOTICE             MIT for the original code; notice about third-party data and generated results
data/raw/, data/processed/  empty in Git; filled locally by the scripts below
docs/                       method documentation per phase
results/                    empty in Git (README only); reports and tables are generated here locally
scripts/                    download, build, run and validation scripts
src/portfolio_engine/       data, risk, optimization, attribution, regression, backtest packages
tests/                      pytest suite; fixtures are synthetic (tests/fixtures/README.md)
```

## Installation

Requires **Python 3.12 or newer** (`requires-python` in `pyproject.toml`). **Only Python 3.13 was actually tested**
(with the exact versions in `requirements.txt`); Python 3.12 is declared because the pinned numpy and scipy need it,
but it has **not** been tested here.

```bash
git clone <repository-url> portfolio-risk-engine && cd portfolio-risk-engine
python3 --version                                # must be 3.12 or newer
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt    # exact tested versions; looser ranges are in pyproject.toml
python -m pytest -q                              # works without the data: data-dependent tests are skipped (with reasons)
```

The scripts are run from the repository root and add `src/` to the import path themselves; the package does not need
to be installed. The dependency installation instructions above have **not** been exercised from scratch by the
author of this repository (the environment used for development had no package-index access; the packages were
already present), so please report any problem.

## Data

The data are the property of their owners. The Data Library
(<https://mba.tuck.dartmouth.edu/pages/faculty/ken.French/data_library.html>) shows no licence or redistribution
terms on the pages reviewed for this project, only the notice "Copyright Eugene F. Fama and Kenneth R. French"
(the downloaded files end with "Copyright 2026 Eugene F. Fama and Kenneth R. French"). Redistribution is
therefore **not assumed to be permitted**: this repository ships none of the files, no processed copy of them, and
no result file that reproduces their per-date return series. **Permission from the data owners has not been
obtained and the licensing question has not been legally resolved** (see `NOTICE`).

Download the three files yourself:

```bash
python scripts/download_data.py            # HTTPS only; verifies every file against data/expected_manifest.json
# or, if you downloaded the three ZIPs in a browser into some folder (names must equal the official ones):
python scripts/download_data.py --register-dir /path/to/folder
```

The downloader accepts only `https://` URLs, follows redirects only to the same host, retries transient network
errors, stages each file as `NAME.part`, checks that it is a valid ZIP with the expected SHA-256, and only then
moves it into `data/raw/`. A file that fails any check is not installed. In `--register-dir` mode all three files
must be present, otherwise nothing is registered.

### The fixed data vintage (CRSP 202609)

All frozen results in this repository were produced from files built on the **CRSP 202609** database (data through
September 2026). The Data Library rebuilds its history whenever it is updated, and its page says that "Historical
returns can change, for example, if CRSP revises its database." A download made after a later release will
therefore normally have a **different SHA-256** and will be **refused** by the downloader. Even if you force it
through, the numbers can differ, so **future data revisions may not reproduce the frozen research results**. This
project cannot confirm that the 202609 files remain downloadable.

If your files do not match, you have two honest options:

* obtain the 202609 files (for example from an archive you hold) and register them; or
* knowingly work with a different vintage: `download_data.py --accept-unverified`, then
  `build_dataset.py --allow-unverified-data`. This adds a **failing** check to the validation report, writes a
  marker file, and every loader then refuses the processed data until you set `PORTFOLIO_ENGINE_ALLOW_UNVERIFIED=1`.
  The vintage guards in `configs/default.yaml` and the exact-number tests will also fail and must be reviewed.
  Results from such a run are new results, not a reproduction.

## Reproduction

```bash
python scripts/download_data.py                 # 1. data (see above)
python scripts/build_dataset.py                 # 2. data/processed/*.csv + results/data_validation_report.md
python scripts/run_factor_regressions.py        # 3. Phase 3-4 outputs (must run before step 4)
python scripts/run_backtest.py                  # 4. Phase 5 outputs (B = 10,000 bootstrap replications)
python -m pytest                                # tests (with data present, the real-data tests run too)
```

Optional validation scripts that regenerate the validation reports: `scripts/validate_optimizers.py`,
`scripts/validate_regression_engine.py`, `scripts/validate_backtest_engine.py` (they need step 3 first).
Seeds are fixed in the scripts and the configuration.

**What was checked, and what was not.** The author ran steps 2 to 4 and the three validation scripts in a clean clone,
with Python 3.13 and the pinned versions, on CRSP vintage 202609 files registered with `--register-dir` (so not
through a live download), and compared the regenerated outputs with the author's original research outputs: they
were byte-for-byte identical. That comparison cannot be repeated by third parties. Regenerating
`results/data_validation_report.md` prints your own registration date, and the validation reports contain
wall-time lines, so those files will differ from run to run. Without the data, the test suite passes with the
data-dependent tests skipped (see below); with the data present, all tests ran and passed in that check.
**Not tested:** a live download from the Data Library, behaviour when the Data Library serves a newer vintage, a
from-scratch `pip install`, and Python versions other than 3.13.

## Outputs

All outputs are generated locally under `results/` and are git-ignored (`results/README.md` is the only tracked
file there). They are derived from third-party data: per-date series (monthly returns, wealth paths, weights,
rolling coefficients, raw-data inspection dump) and also the aggregated tables and reports. None of them is part of
this release because their redistribution status is unresolved. Folder layout after a full run:

| path | produced by |
|---|---|
| `results/data_validation_report.md` | `scripts/build_dataset.py` |
| `results/factor_regression/*.csv`, `results/factor_regression_report.md` | `scripts/run_factor_regressions.py` |
| `results/backtest/*.csv`, `results/backtest_report.md` | `scripts/run_backtest.py` |
| `results/*_validation_report.md` | the three `scripts/validate_*.py` |
| `results/data_inspection.txt` | `scripts/inspect_raw.py` (raw rows; never commit) |

The Phase 5 documentation and `scripts/run_backtest.py` mention a Phase 4 CSV (`strategy_monthly_returns.csv`);
step 3 generates it, and `run_backtest.py` compares against it only if it exists.

## References and acknowledgements

Data: Kenneth R. French Data Library, Tuck School of Business at Dartmouth (Fama and French), CRSP vintage 202609;
please cite it as the Data Library asks.

* Fama, E. F. and French, K. R. (1993). Common risk factors in the returns on stocks and bonds. *Journal of
  Financial Economics* 33.
* Fama, E. F. and French, K. R. (2015). A five-factor asset pricing model. *Journal of Financial Economics* 116.
* Carhart, M. M. (1997). On persistence in mutual fund performance. *Journal of Finance* 52.
* Ledoit, O. and Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal
  of Multivariate Analysis* 88.
* Spinu, F. (2013). An algorithm for computing risk parity weights. SSRN working paper.
* Newey, W. K. and West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation
  consistent covariance matrix. *Econometrica* 55.
* Newey, W. K. and West, K. D. (1994). Automatic lag selection in covariance matrix estimation. *Review of
  Economic Studies* 61.
* Politis, D. N. and Romano, J. P. (1994). The stationary bootstrap. *Journal of the American Statistical
  Association* 89.
* Politis, D. N. and White, H. (2004). Automatic block-length selection for the dependent bootstrap. *Econometric
  Reviews* 23; with the correction of Patton, A., Politis, D. N. and White, H. (2009), *Econometric Reviews* 28.
* Jobson, J. D. and Korkie, B. (1981), *Journal of Finance* 36, and Memmel, C. (2003), *Finance Letters* 1, on
  comparing Sharpe ratios; Ledoit, O. and Wolf, M. (2008). Robust performance hypothesis testing with the Sharpe
  ratio. *Journal of Empirical Finance* 15.
* Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics* 6.
* Benjamini, Y. and Yekutieli, D. (2001). The control of the false discovery rate in multiple testing under
  dependency. *Annals of Statistics* 29.

## Licence

The MIT licence in `LICENSE` covers the **original code** of this project (`src/`, `scripts/`, `tests/`, `configs/`),
copyright held by Samrat Swayam as supplied by the project owner (ownership has not been independently verified).
**It does not cover any third-party data.** See `NOTICE` for the data and for the status of the generated results.
