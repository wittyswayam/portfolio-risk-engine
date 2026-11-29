# Test fixtures

`ff5_synthetic.csv`, `mom_synthetic.csv` and `p25_synthetic.csv` are **synthetic**. Every number in them is
invented (constants or a deterministic formula in `make_synthetic_fixtures.py`). They contain no Kenneth French
Data Library data. Only the *layout* imitates the real CSV files: preamble lines, header rows, table titles,
6-digit monthly and 4-digit annual date tokens, an annual block, several tables in one file (25 portfolios) and a
trailing footer line. The preamble and footer text is written for this project.

Regenerate them with `python tests/fixtures/make_synthetic_fixtures.py`.

Tests that need an invalid structure (gaps, glued footer, missing codes) derive it in memory from these files.
Behaviour on the real files is tested separately in `tests/test_pipeline_real_data.py`, which is skipped when
the datasets have not been downloaded (see the README, section "Data").
