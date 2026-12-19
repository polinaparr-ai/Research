# NORI-D price-risk model

1. `prep.py` reads the World Bank Pink Sheet monthly workbook (CMO-Historical-Data-Monthly.xlsx, from worldbank.org/commodities) and writes `prices.csv` (copper, nickel, aluminium, zinc, $/t, monthly).
   `python3 prep.py CMO-Historical-Data-Monthly.xlsx prices.csv`
2. `backtest.py` runs the walk-forward test of a gradient-boosted quantile model against the historical baseline (12-month horizon, origins 2000-2025). Writes `backtest_summary.json`.
3. `simulate.py` runs 10,000 block-bootstrapped price paths to 2035 and the hedge grid. Writes `risk.json`.

The scripts expect `data/prices.csv` and write to `data/`; run them from a folder that contains a `data` subfolder.
Requires numpy, pandas, scikit-learn, openpyxl.
4. `ops_opt.py` adds operating risk (collector uptime, nodule pick-up, metal recovery, ramp-up, cost) to the same price paths and searches 351 hedge combinations for the best bad-case protection within 5% of expected margin. Writes `ops_opt.json`.

Copper forwards in both models are priced at the expected future price in the simulation; nickel floors at their average payout plus a 10% bank margin (ops_opt) or at fair value (simulate).
