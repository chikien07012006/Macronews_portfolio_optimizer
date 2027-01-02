"""How much do the news views contribute? Ablations, placebo and bootstrap tests.

    python -m simulation.ablation                        # about 5 minutes with 4 processes
    python -m simulation.ablation --placebos 0           # without the placebo, about 1 minute

Every variant runs over the whole window once; results are then reported separately for the
validation period (2013-2017) and the test period (2018-2023). Nothing is tuned here.

    source    no views | technical | news | technical + news
    feature   technical + news without STANCE, without D_STANCE, without SENT
    mean      the views without the average past return that the Ridge intercept contains
    placebo   technical + news, with the news series shifted in time by a random number of
              weeks. This keeps how the series behaves but breaks its link to the market, so
              it shows what "news" without information would do.

Writes ``ablation_*.csv`` to ``<out>/results/``; ``python -m simulation.report`` makes the
figures and tables.
"""
from __future__ import annotations

import argparse
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from common.config import PROJECT_ROOT, Settings, load_config
from data_pipeline.database import connect
from data_pipeline.market_data import weekly_risk_free
from simulation.backtest import BacktestResult, run_backtest
from simulation.metrics import compute_metrics
from simulation.strategies import Inputs, bl_no_views, bl_with_views

log = logging.getLogger(__name__)

NO_VIEWS, TECH, NEWS, FULL = "No views", "Technical", "News", "Technical + news"
NEWS_FEATURES = ("STANCE", "D_STANCE", "SENT")
MIN_SHIFT = 52          # weeks; a smaller shift would leave the placebo close to the real series
BLOCK_WEEKS = 8         # mean block length of the stationary bootstrap
RESAMPLES = 5000


# ---------------------------------------------------------------- variants

def variants(inp: Inputs) -> dict[str, tuple[str, str, Inputs, object]]:
    """name -> (group, reference variant, inputs, strategy)."""
    out = {
        NO_VIEWS: ("source", "", inp, bl_no_views(inp)),
        TECH: ("source", NO_VIEWS, inp, bl_with_views(inp, "tech")),
        NEWS: ("source", NO_VIEWS, inp, bl_with_views(inp, "news")),
        FULL: ("source", TECH, inp, bl_with_views(inp, "tech", "news")),
    }
    for feature in NEWS_FEATURES:
        other = inp.with_news(inp.news.drop(columns=feature))
        out[f"Without {feature}"] = ("feature", FULL, other, bl_with_views(other, "tech", "news"))
    for name, sources in ((TECH, ["tech"]), (NEWS, ["news"]), (FULL, ["tech", "news"])):
        other = inp.with_news()
        out[f"{name}, mean removed"] = ("mean", NO_VIEWS, other,
                                        bl_with_views(other, *sources, remove_mean=True))
    return out


def shift_news(news: pd.DataFrame, weeks: int) -> pd.DataFrame:
    """Move the weekly news series by ``weeks`` decision weeks, wrapping around at the end."""
    wide = news.unstack("ticker")
    shifted = pd.DataFrame(np.roll(wide.to_numpy(), weeks, axis=0), index=wide.index, columns=wide.columns)
    return shifted.stack("ticker", future_stack=True)[news.columns]


def placebo_shifts(n_weeks: int, count: int, seed: int = 0) -> list[int]:
    """Different random shifts, at least a year away from the true position on both sides."""
    possible = np.arange(MIN_SHIFT, n_weeks - MIN_SHIFT + 1)
    if count > len(possible):
        raise ValueError(f"at most {len(possible)} different placebos are possible")
    return sorted(int(s) for s in np.random.default_rng(seed).choice(possible, count, replace=False))


# ---------------------------------------------------------------- statistics

def split_periods(cfg, decisions: pd.DatetimeIndex) -> dict[str, pd.DatetimeIndex]:
    """Decision dates of the validation and the test period."""
    test = pd.Timestamp(cfg.periods.test_start)
    parts = {"validation": decisions[decisions < test], "test": decisions[decisions >= test]}
    return {name: d for name, d in parts.items() if len(d) > 52}


def period_metrics(result: BacktestResult, rf: pd.Series, decisions: pd.DatetimeIndex) -> dict[str, float]:
    first, last = decisions[0], decisions[-1]
    return compute_metrics(result.nav.loc[first:last], rf, result.turnover.loc[first:last], decisions)


def excess_returns(result: BacktestResult, rf: pd.Series, decisions: pd.DatetimeIndex) -> pd.Series:
    weekly = result.nav.reindex(decisions).pct_change().iloc[1:]
    return weekly - rf.reindex(weekly.index)


def sharpe(x: np.ndarray) -> np.ndarray:
    """Annualized Sharpe ratio of weekly excess returns along the last axis."""
    return x.mean(axis=-1) / x.std(axis=-1, ddof=1) * np.sqrt(52)


def bootstrap_indices(n: int, block: float, resamples: int, rng: np.random.Generator) -> np.ndarray:
    """Stationary bootstrap (Politis and Romano, 1994): blocks of random length, mean ``block``."""
    index = np.empty((resamples, n), dtype=int)
    index[:, 0] = rng.integers(n, size=resamples)
    new_block = rng.random((resamples, n)) < 1 / block
    starts = rng.integers(n, size=(resamples, n))
    for k in range(1, n):
        index[:, k] = np.where(new_block[:, k], starts[:, k], (index[:, k - 1] + 1) % n)
    return index


def sharpe_difference(a: pd.Series, b: pd.Series, block: float = BLOCK_WEEKS,
                      resamples: int = RESAMPLES, seed: int = 0) -> dict[str, float]:
    """Sharpe(a) - Sharpe(b) with a 95% interval and a two-sided p-value for "no difference".

    Both series are resampled with the same weeks, which keeps their correlation.
    """
    if not a.index.equals(b.index):
        raise ValueError("both strategies must cover the same weeks")
    index = bootstrap_indices(len(a), block, resamples, np.random.default_rng(seed))
    observed = float(sharpe(a.to_numpy()) - sharpe(b.to_numpy()))
    draws = sharpe(a.to_numpy()[index]) - sharpe(b.to_numpy()[index])
    low, high = np.quantile(draws, [0.025, 0.975])
    p = (1 + np.sum(np.abs(draws - observed) >= abs(observed))) / (1 + resamples)
    return {"difference": observed, "low": float(low), "high": float(high), "p_value": float(p)}


def forecast_table(inp: Inputs, decisions: pd.DatetimeIndex) -> pd.DataFrame:
    """Every Ridge forecast next to what then happened: one row per source, week and ETF."""
    parts = [inp.forecasts(source, t).assign(source=source, decision_date=t)
             for source in ("tech", "news") for t in decisions]
    out = pd.concat(parts).rename_axis("ticker").reset_index()
    actual = inp.target.stack().rename("actual").rename_axis(["decision_date", "ticker"])
    out = out.merge(actual.reset_index(), on=["decision_date", "ticker"], how="left")
    out["signal"] = out["q"] - out["mean"]
    out["is_view"] = out["q"].abs() > inp.cfg.views.signal_threshold * np.sqrt(out["sigma2"])
    return out


def forecast_quality(forecasts: pd.DataFrame, periods: dict[str, pd.DatetimeIndex]) -> pd.DataFrame:
    """What the views consist of and whether the feature part predicts anything.

    mean_share    average share of a view that is the ETF's own past average return
    signal_corr   correlation of q - mean with actual - mean, all ETF-weeks
    oos_r2        1 - MSE(q) / MSE(mean): above 0 only if the features beat the past average
    """
    rows = []
    for period, decisions in periods.items():
        part = forecasts[forecasts["decision_date"].isin(decisions)].dropna(subset="actual")
        for source, g in part.groupby("source"):
            views = g[g["is_view"]]
            surprise = g["actual"] - g["mean"]
            rows.append({
                "period": period, "source": source, "forecasts": len(g), "views": len(views),
                "positive_views": int((views["q"] > 0).sum()),
                "mean_share": (views["mean"] / views["q"]).mean(),
                "signal_corr": g["signal"].corr(surprise),
                "oos_r2": 1 - ((g["actual"] - g["q"]) ** 2).sum() / (surprise ** 2).sum(),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- placebo processes

_worker: dict = {}


def _start_worker(db, cfg, start, end, cov, tech) -> None:
    conn = connect(db)
    inp = Inputs(conn, cfg)
    inp._cov, inp._forecasts["tech"] = cov, tech        # computed once by the parent
    _worker.update(conn=conn, inp=inp, start=start, end=end, rf=weekly_risk_free(conn))


def _run_placebo(shift: int) -> list[dict]:
    inp, rf = _worker["inp"], _worker["rf"]
    other = inp.with_news(shift_news(inp.news, shift))
    result = run_backtest(_worker["conn"], bl_with_views(other, "tech", "news"), inp.cfg,
                          _worker["start"], _worker["end"], f"placebo {shift}")
    return [{"shift": shift, "period": period, **period_metrics(result, rf, d)}
            for period, d in split_periods(inp.cfg, result.decisions).items()]


def run_placebos(db, inp: Inputs, start: str, end: str, count: int, workers: int) -> pd.DataFrame:
    shifts = placebo_shifts(inp.news.index.get_level_values("decision_date").nunique(), count)
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(variable, "1")        # one thread per process, or they slow each other down
    rows = []
    with ProcessPoolExecutor(workers, initializer=_start_worker,
                             initargs=(db, inp.cfg, start, end, inp._cov, inp._forecasts["tech"])) as pool:
        for n, part in enumerate(pool.map(_run_placebo, shifts), 1):
            rows += part
            if n % 10 == 0 or n == count:
                log.info("  placebo %d/%d", n, count)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Ablations, placebo and bootstrap tests of the news views.")
    parser.add_argument("--start", default=str(cfg.periods.validation_start))
    parser.add_argument("--end", default=str(cfg.periods.end))
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports"))
    parser.add_argument("--placebos", type=int, default=50, help="number of placebo runs (default 50)")
    parser.add_argument("--workers", type=int, default=4, help="processes for the placebo runs (default 4)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = Path(args.out) / "results"
    out.mkdir(parents=True, exist_ok=True)

    db = Settings.from_env().db_path
    conn = connect(db)
    rf = weekly_risk_free(conn)
    inp = Inputs(conn, cfg)

    results, groups, rows = {}, {}, []
    for name, (group, reference, inputs, strategy) in variants(inp).items():
        t0 = time.perf_counter()
        result = results[name] = run_backtest(conn, strategy, cfg, args.start, args.end, name)
        groups[name] = (group, reference)
        periods = split_periods(cfg, result.decisions)
        # the variants of one group share an Inputs object, so count only this variant's sources
        views = inputs.views_used() if name != NO_VIEWS else pd.DataFrame(columns=["decision_date", "source"])
        if group == "source":
            views = views[views["source"].isin({TECH: ["tech"], NEWS: ["news"]}.get(name, ["tech", "news"]))]
        for period, decisions in periods.items():
            used = views[views["decision_date"].isin(decisions)]["source"]
            rows.append({"variant": name, "group": group, "period": period,
                         **period_metrics(result, rf, decisions),
                         "tech_views": int((used == "tech").sum()), "news_views": int((used == "news").sum())})
        log.info("%-32s %5.1f s", name, time.perf_counter() - t0)
    metrics = pd.DataFrame(rows)

    differences = []
    for name, (group, reference) in groups.items():
        pairs = [reference] if reference else []
        if name == FULL:
            pairs.append(NO_VIEWS)
        for other in pairs:
            for period, decisions in periods.items():
                differences.append({"variant": name, "reference": other, "group": group, "period": period,
                                    **sharpe_difference(excess_returns(results[name], rf, decisions),
                                                        excess_returns(results[other], rf, decisions))})
    differences = pd.DataFrame(differences)
    forecasts = forecast_table(inp, result.decisions)
    quality = forecast_quality(forecasts, periods)

    metrics.to_csv(out / "ablation_metrics.csv", index=False)
    differences.to_csv(out / "ablation_sharpe_differences.csv", index=False)
    quality.to_csv(out / "ablation_forecast_quality.csv", index=False)
    (forecasts.groupby(["source", "decision_date"])[["mean", "signal"]].mean()
     .to_csv(out / "ablation_forecast_parts.csv"))
    news = inp.news.xs(inp.assets[0], level="ticker")
    news.to_csv(out / "news_features.csv")

    with pd.option_context("display.width", 160, "display.max_columns", 20, "display.float_format", "{:.3f}".format):
        columns = ["ann_return", "ann_vol", "sharpe", "max_drawdown", "ann_turnover", "tech_views", "news_views"]
        for period in periods:
            log.info("\n=== %s\n%s", period, metrics[metrics["period"] == period].set_index("variant")[columns])
        log.info("\nSharpe differences (95%% interval, p-value of no difference)\n%s", differences.to_string(index=False))
        log.info("\nForecast quality\n%s", quality.to_string(index=False))

    if args.placebos:
        placebo = run_placebos(db, inp, args.start, args.end, args.placebos, args.workers)
        placebo.to_csv(out / "ablation_placebo.csv", index=False)
        for period in periods:
            fake = placebo.loc[placebo["period"] == period, "sharpe"]
            real = metrics.loc[(metrics["variant"] == FULL) & (metrics["period"] == period), "sharpe"].item()
            p = (1 + (fake >= real).sum()) / (1 + len(fake))
            log.info("%s: Sharpe with real news %.3f, placebo mean %.3f (%.3f to %.3f), p = %.3f",
                     period, real, fake.mean(), fake.min(), fake.max(), p)
    else:
        (out / "ablation_placebo.csv").unlink(missing_ok=True)      # would belong to another run
    conn.close()
    log.info("results written to %s", out)


if __name__ == "__main__":
    main()
