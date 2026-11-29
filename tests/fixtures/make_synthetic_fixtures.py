#!/usr/bin/env python3
"""Generate the SYNTHETIC parser fixtures in this directory.

The numbers are invented (fixed constants or a simple deterministic formula). They are NOT Kenneth French
Data Library data. Only the file *structure* (header rows, table titles, 6-digit monthly and 4-digit annual
date tokens, section order, a trailing footer line) imitates the real CSV layout, so that the parser can be
tested without redistributing any third-party data.

    python tests/fixtures/make_synthetic_fixtures.py

Fixture text is written in this project's own words. Line 1 of each file carries the vintage marker sentence
because the parser extracts the CRSP vintage from it.
"""
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

VINTAGE_LINE = "Synthetic test fixture, not real data; layout imitation (created using the 202609 CRSP database)."
FOOTER = "Synthetic fixture footer line, not a data row."


def row(token, values, fmt):
    return f"{token}," + ",".join(format(v, fmt) for v in values)


def ff5():
    monthly = [
        [1.11, -0.22, 0.33, 0.44, -0.55, 0.20],
        [-2.50, 0.75, -1.25, 0.60, 0.15, 0.21],
        [3.05, -1.10, 0.90, -0.35, 1.45, 0.22],
        [0.95, 0.40, -0.65, 1.20, -0.85, 0.23],
        [-1.70, 1.30, 0.55, -0.90, 0.25, 0.24],
        [2.20, -0.45, 1.05, 0.10, -1.35, 0.25],
    ]
    annual = [[9.10, 1.20, -3.30, 4.40, 2.50, 3.60], [7.70, -2.80, 5.90, 0.60, -1.10, 3.90]]
    head = ",Mkt-RF,SMB,HML,RMW,CMA,RF"
    lines = [VINTAGE_LINE, "Invented values in the layout of a five-factor monthly file.", ""]
    lines += [head] + [row(f"{196307 + i}", v, "8.2f") for i, v in enumerate(monthly)]
    lines += ["", " Annual Factors: January-December ", head]
    lines += [row(f"  {1964 + i}", v, "8.2f") for i, v in enumerate(annual)]
    lines += ["", FOOTER]
    return "\n".join(lines) + "\n"


def mom():
    monthly = [0.50, -1.25, 2.75, 3.00, -0.75, 1.50]
    annual = [20.25, 15.50]
    lines = [VINTAGE_LINE, "Invented values in the layout of a one-column momentum file.", "",
             "Missing data would be indicated by -99.99 or -999 (none are present here).", "",
             ",Mom"]
    lines += [row(f"{192701 + i}", [v], "8.2f") for i, v in enumerate(monthly)]
    lines += ["", "Annual Factors:", "January-December ", ",Mom"]
    lines += [row(f"  {1927 + i}", [v], "8.2f") for i, v in enumerate(annual)]
    lines += ["", FOOTER]
    return "\n".join(lines) + "\n"


def p25():
    cols = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())["data"]["sources"][2]["expected_columns"]
    head = "," + ",".join(cols)

    def grid(n_rows, base, scale):
        out = []
        for i in range(n_rows):
            out.append([round(((7 * i + 3 * j + base) % 17 - 8) * scale + 0.1111, 4) for j in range(25)])
        return out

    vw = grid(4, 0, 0.4321)
    ew = grid(4, 5, 0.3987)
    vw[0][0], vw[1][0], ew[0][0] = 1.2345, -0.6789, 2.3456      # constants the tests check
    vw_a = [[round(10 + 1.7 * j, 4) for j in range(25)], [round(12 + 1.3 * j, 4) for j in range(25)]]
    ew_a = [[round(8 + 1.9 * j, 4) for j in range(25)], [round(14 + 1.1 * j, 4) for j in range(25)]]
    nf = [[5 + (i + j) % 40 for j in range(25)] for i in range(2)]

    def table(title, token0, vals, fmt, annual=False):
        toks = [f"  {1927 + i}" if annual else f"{token0 + i}" for i in range(len(vals))]
        return ["", f"  {title}", head] + [row(t, v, fmt) for t, v in zip(toks, vals)]

    lines = [VINTAGE_LINE, "Invented values in the layout of a 25-portfolio file with several tables.", "",
             "Missing data would be indicated by -99.99 or -999 (none are present here).", "",
             "Layout note one.", "", "Layout note two."]
    lines += table("Average Value Weighted Returns -- Monthly", 192607, vw, "10.4f")
    lines += table("Average Equal Weighted Returns -- Monthly", 192607, ew, "10.4f")
    lines += table("Average Value Weighted Returns -- Annual", 0, vw_a, "10.4f", annual=True)
    lines += table("Average Equal Weighted Returns -- Annual", 0, ew_a, "10.4f", annual=True)
    lines += table("Number of Firms in Portfolios", 192607, nf, "7d")
    lines += ["", FOOTER]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    for name, text in (("ff5_synthetic.csv", ff5()), ("mom_synthetic.csv", mom()), ("p25_synthetic.csv", p25())):
        (HERE / name).write_text(text)
        print("wrote", HERE / name)
