# simulation

The week-by-week replay: it builds features and views from point-in-time data, calls
[optimization](../optimization/) for target weights, simulates execution and costs, and
computes metrics and report artifacts.

## Run it

From the repository root, after the data is downloaded (see [data_pipeline](../data_pipeline/)):

```bash
# Development / validation run: preserves the 2018-2023 holdout.
python -m simulation.experiment --start 2013-01-01 --end 2017-12-31 --out reports/validation
python -m simulation.report --out reports/validation

# Full period: strategies, then ablations, then figures and tables in reports/
python -m simulation.experiment
python -m simulation.ablation
python -m simulation.report
```

| Option (`simulation.experiment`) | Meaning |
|---|---|
| `--start`, `--end` | Backtest window. Defaults: `periods.validation_start` to `periods.end`. |
| `--out DIR` | Output directory; results go to `DIR/results/`. Default: `reports/`. |
| `--only NAME ...` | Run a subset of strategies (names as in the table below). |
| `--save-db` | Also store each run, its configuration, NAV and weights in SQLite. |

`simulation.ablation` takes `--start`, `--end`, `--out`, `--placebos N` (default 50; 0 skips them) and
`--workers N` (default 4).

`simulation.report --out DIR` reads `DIR/results/` and writes figures (PDF and PNG) to
`DIR/figures/` and tables (CSV and LaTeX) to `DIR/tables/`.

Do not inspect or tune against 2018-2023 while developing: the default window includes it.

## Files

| File | Purpose |
|---|---|
| [features.py](features.py) | Momentum, short-term reversal and volatility, standardized across assets within each week. |
| [views.py](views.py) | Ridge view generator: trains on weeks whose 4-week label is already known at the decision date (purged, expanding window) and returns absolute views `(P, q, Ω)`. Shared by technical and news features. |
| [strategies.py](strategies.py) | The main method and every baseline as a `strategy(t, w_current) -> weights` function, plus the `Inputs` object that caches the covariance per date so all strategies share one risk estimate. |
| [backtest.py](backtest.py) | Replay loop: decide at close of *t*, trade at the next trading-day close, charge costs on turnover (sum of absolute weight changes), mark to market daily; `save_run` persists a run. |
| [metrics.py](metrics.py) | Annualized return and volatility, Sharpe, Sortino, maximum drawdown, CVaR 95%, turnover. |
| [experiment.py](experiment.py) | Command-line runner over all strategies; writes CSVs. |
| [ablation.py](ablation.py) | Contribution of the news views: leave-one-out, mean removed, placebo with time-shifted news, bootstrap of Sharpe differences. |
| [report.py](report.py) | Figures F1-F7 and tables T1-T3 from the CSV files. |

## Strategies

`BL + technical + news` (main), `BL + technical views`, `BL + news views`, `BL (no views)`, `Markowitz`, `Min variance`,
`Inverse volatility`, `Equal weight`, `SPY buy-and-hold`. See the table in the
[root README](../README.md#experiments) for what each one isolates.

## Outputs in `results/`

| File | Content |
|---|---|
| `nav_daily.csv` | Daily net asset value, one column per strategy, starting at 1.0. |
| `returns_weekly.csv`, `rf_weekly.csv` | Weekly strategy returns and risk-free rate at decision dates. |
| `turnover.csv` | Turnover (sum of absolute weight changes) at each execution date; the first trade from cash is 1.0. |
| `weights_<strategy>.csv` | Target weights at each execution date. |
| `views.csv` | Every view used: decision date, source (`tech` or `news`), ETF, forecast q and its Ω entry. |
| `news_features.csv` | Weekly z-scores of STANCE, D_STANCE and SENT. |
| `ablation_metrics.csv` | Metrics and number of views per ablation variant and period. |
| `ablation_sharpe_differences.csv` | Sharpe differences with 95% interval and p-value. |
| `ablation_forecast_quality.csv`, `ablation_forecast_parts.csv` | Forecasting power; weekly split into past average and feature part. |
| `ablation_placebo.csv` | Metrics of every placebo run. |
| `metrics.csv` | One row per strategy; the source of table T1. |

## Point-in-time rules

At decision date *t* only data up to the close of *t* is used. Ridge labels look ahead by
construction, so training weeks are chosen so that each label is fully realized by *t*. These
rules are covered by [test_backtest.py](../tests/test_backtest.py),
[test_features.py](../tests/test_features.py), [test_strategies.py](../tests/test_strategies.py), [test_views.py](../tests/test_views.py) and
[test_metrics.py](../tests/test_metrics.py).
