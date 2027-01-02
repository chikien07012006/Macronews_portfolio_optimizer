# tests

pytest suite. Run from the repository root:

```bash
pytest                      # everything
pytest tests/test_views.py  # one module
```

The tests use synthetic data, temporary SQLite files and fakes for the web requests and
the language models; they need no network access, downloaded data or PyTorch.

| Area | Modules |
|---|---|
| Configuration and calendar | `test_config.py`, `test_calendar.py` |
| Data pipeline | `test_database.py`, `test_download_market.py`, `test_download_fred.py`, `test_download_fomc.py`, `test_market_data.py` |
| Text | `test_preprocess.py`, `test_score.py`, `test_news_features.py` |
| Optimization | `test_ledoit_wolf.py`, `test_prior.py`, `test_black_litterman.py`, `test_optimizer.py`, `test_baselines.py` |
| Simulation | `test_features.py`, `test_views.py`, `test_strategies.py`, `test_backtest.py`, `test_metrics.py`, `test_ablation.py` |

Look-ahead bias is the main failure mode of a backtest, so anything that touches time is
tested for it: decision and execution dates, document week assignment, feature windows, Ridge
training windows and trade timing.
