# reports

Generated results, figures and tables. Do not edit by hand; regenerate with:

```bash
python -m simulation.experiment      # nine strategies -> results/
python -m simulation.ablation        # ablations, placebo, bootstrap -> results/ablation_*.csv
python -m simulation.report          # figures/ and tables/
```

All three accept `--out DIR`, for example `--out reports/validation`. What the results mean is
explained in the [main README](../README.md#findings).

| Figure | Content |
|---|---|
| F1 | Value of one dollar, by source of views and against the baselines |
| F2 | Drawdown from the previous peak |
| F3 | Rolling 52-week Sharpe ratio and volatility |
| F4 | The three weekly news features |
| F5 | Sharpe differences with 95% bootstrap intervals |
| F6 | Forecasts split into past average return and the part added by the features |
| F7 | Sharpe ratio with the real news against time-shifted news |

| Table | Content |
|---|---|
| T1 | Performance of all strategies, 2013-2023 |
| T2 | Calendar-year returns |
| T3 | Ablation, separately for 2013-2017 and 2018-2023 |

Figures are stored as PDF and PNG, tables as CSV and LaTeX. The files in [results/](results/) are described
in [simulation/README.md](../simulation/README.md#outputs-in-results).

**Before citing:** the price-based strategies were already run on 2018-2023 in November, so this period is
not an untouched test for them.
