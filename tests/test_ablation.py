import numpy as np
import pandas as pd
import pytest

from simulation.ablation import (MIN_SHIFT, bootstrap_indices, forecast_quality, placebo_shifts,
                                 sharpe_difference, shift_news)
from simulation.views import views_from_forecasts

WEEKS = pd.date_range("2013-01-04", periods=300, freq="W-FRI")


def test_shift_moves_all_assets_together_and_wraps():
    index = pd.MultiIndex.from_product([WEEKS[:5], ["B", "A"]], names=["decision_date", "ticker"])
    news = pd.DataFrame({"STANCE": np.repeat(np.arange(5.0), 2), "SENT": np.repeat(np.arange(5.0) * 10, 2)}, index=index)
    shifted = shift_news(news, 2)
    for ticker in ("A", "B"):
        one = shifted.xs(ticker, level="ticker")
        assert one["STANCE"].tolist() == [3, 4, 0, 1, 2]
        assert one["SENT"].tolist() == [30, 40, 0, 10, 20]
    pd.testing.assert_frame_equal(shift_news(news, 0).loc[index], news)


def test_placebo_shifts_are_distinct_and_far_from_zero():
    shifts = placebo_shifts(771, 50)
    assert len(set(shifts)) == 50 and shifts == placebo_shifts(771, 50)
    assert min(shifts) >= MIN_SHIFT and max(shifts) <= 771 - MIN_SHIFT
    with pytest.raises(ValueError):
        placebo_shifts(110, 50)


def test_bootstrap_blocks_have_the_requested_mean_length():
    index = bootstrap_indices(500, 8, 400, np.random.default_rng(0))
    assert index.min() >= 0 and index.max() < 500
    breaks = (np.diff(index, axis=1) % 500 != 1).mean()
    assert breaks == pytest.approx(1 / 8, rel=0.05)


def test_sharpe_difference_detects_only_real_differences():
    rng = np.random.default_rng(1)
    base = pd.Series(rng.normal(0.002, 0.02, 300), index=WEEKS)
    same = sharpe_difference(base, base)
    assert same["difference"] == 0 and same["p_value"] == 1
    better = sharpe_difference(base + 0.004, base, resamples=1000)
    assert better["low"] > 0 and better["p_value"] < 0.01
    noise = sharpe_difference(base + rng.normal(0, 0.002, 300), base, resamples=1000)
    assert noise["low"] < 0 < noise["high"] and noise["p_value"] > 0.05
    with pytest.raises(ValueError):
        sharpe_difference(base, base.iloc[1:])


def test_removing_the_mean_keeps_only_the_feature_part():
    forecasts = pd.DataFrame({"q": [0.02, 0.005, 0.02], "mean": [0.019, 0.025, 0.0], "sigma2": [0.0004] * 3},
                             index=["A", "B", "C"])      # sigma 2%, threshold 1%
    _, q, _ = views_from_forecasts(forecasts, ["A", "B", "C"], 0.5, 1.0)
    assert q.index.tolist() == ["tech:A", "tech:C"]
    prior = pd.Series({"C": 0.004, "B": 0.003, "A": 0.002})
    P, q, omega = views_from_forecasts(forecasts, ["A", "B", "C"], 0.5, 2.0, "news", prior)
    assert q.to_dict() == pytest.approx({"news:B": 0.003 - 0.02, "news:C": 0.004 + 0.02})
    assert P.loc["news:B"].tolist() == [0, 1, 0] and omega.loc["news:B", "news:B"] == pytest.approx(0.0008)


def test_forecast_quality():
    rng = np.random.default_rng(2)
    signal, n = rng.normal(0, 0.01, 300), 300
    base = pd.DataFrame({"decision_date": WEEKS, "ticker": "A", "mean": 0.01, "signal": signal, "q": 0.01 + signal,
                         "sigma2": 1e-4, "is_view": np.abs(0.01 + signal) > 0.005})
    good = base.assign(source="good", actual=0.01 + signal)
    bad = base.assign(source="bad", actual=0.01 - signal)
    table = forecast_quality(pd.concat([good, bad]), {"all": WEEKS}).set_index("source")
    assert table.loc["good", "signal_corr"] == pytest.approx(1) and table.loc["good", "oos_r2"] == pytest.approx(1)
    assert table.loc["bad", "signal_corr"] == pytest.approx(-1) and table.loc["bad", "oos_r2"] == pytest.approx(-3)
    assert table.loc["good", "forecasts"] == n
