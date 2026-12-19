# NORI-D price- and operating-risk models

1. `prep.py` reads the World Bank Pink Sheet monthly workbook (CMO-Historical-Data-Monthly.xlsx, from worldbank.org/commodities) and writes `prices.csv` (copper, nickel, aluminium, zinc, $/t, monthly).
   `python3 prep.py CMO-Historical-Data-Monthly.xlsx prices.csv`
2. `backtest.py` runs the walk-forward test of a gradient-boosted quantile model against the historical baseline (12-month horizon, origins 2000-2025), with a Diebold-Mariano test (Newey-West, lag 11). Writes `backtest_summary.json`.
3. `simulate.py` runs 10,000 block-bootstrapped price paths to 2035 and the hedge grid. Writes `risk.json`.
4. `ops_opt.py` adds operating risk (collector uptime, nodule pick-up, metal recovery, cost) to the same price paths and searches 533 hedge combinations for the best bad-case protection within 5% of expected margin. Writes `ops_opt.json`.

The scripts expect `data/prices.csv` and write to `data/`; run them from a folder that contains a `data` subfolder.
Requires numpy, pandas, scikit-learn, openpyxl.

Conventions (after the independent audit, December 2026):
- Every metal's simulated paths are scaled so the average price each month equals today's price (flat forward curve). Copper forwards are sold at today's price, with a 1.5% dealing and margin cost in `ops_opt.py`.
- Risk is measured over the first 3 commercial years (the first years with at least 1 Mt of nodules planned).
- In `ops_opt.py`, hedges never exceed the output reached in 90% of simulated paths; nickel floors cost their average payout plus a 10% bank margin. TMC's planned volumes already include its ramp-up, so no extra ramp-up factor is applied.
- All margins are before royalties, freight and processing tolls, and assume 100% payable metal.
