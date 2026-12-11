# Hybrid Quantum-Classical Monte Carlo forecaster

Companion code for: M. Lemiashuk, P. Ghayour, "A Hybrid Quantum-Classical
Monte Carlo Architecture for Distributional Forecasting of Financial Time
Series" (working draft, December 2026).

## Contents

- `hqmc_experiment.py`: full experiment (data, models, baselines, tests)
- `results/`: outputs of the run reported in the paper (`results.json`,
  `results_table.tex`, `run_log.txt`, `fig_loss.pdf`, `fig_probs.pdf`,
  `prices.csv`)

## Run

```
pip install torch numpy scipy matplotlib yfinance arch
python hqmc_experiment.py
```

Runtime on a CPU: about 4 to 20 minutes. Seeds, date range and
hyperparameters are fixed in the script. To reuse the saved price series,
set `PRICES_CSV = "results/prices.csv"` in the script.

## Status

Private working draft. No claim of quantum advantage is made.
