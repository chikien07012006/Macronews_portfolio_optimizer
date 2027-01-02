import numpy as np
import pandas as pd
import pytest

from common.config import load_config
from data_pipeline.database import connect, upsert
from optimization.black_litterman import posterior
from simulation.experiment import view_counts
from simulation.strategies import STRATEGIES, Inputs
from simulation.views import stack_views

CFG = load_config(overrides={"news.zscore_weeks": 20, "views.min_train_weeks": 30,
                             "views.signal_threshold": 0.05,
                             "optimizer.turnover_penalty": 0.0})     # else weak views cause no trade
ASSETS = list(CFG.universe.core)


def views(name, assets, q, var):
    labels = [f"{name}:{a}" for a in assets]
    P = pd.DataFrame(0.0, index=labels, columns=["A", "B", "C"])
    for label, asset in zip(labels, assets):
        P.loc[label, asset] = 1.0
    return P, pd.Series(q, index=labels, dtype=float), pd.DataFrame(np.diag(var), index=labels, columns=labels, dtype=float)


def test_stack_views_is_block_diagonal():
    P, q, omega = stack_views(views("tech", ["A", "B"], [0.01, 0.02], [1, 2]), views("news", ["B"], [-0.03], [3]))
    assert P.index.tolist() == ["tech:A", "tech:B", "news:B"]
    assert q.tolist() == [0.01, 0.02, -0.03]
    np.testing.assert_array_equal(omega.to_numpy(), np.diag([1.0, 2.0, 3.0]))


def test_stack_views_with_an_empty_source_changes_nothing():
    tech, none = views("tech", ["A"], [0.01], [1]), views("news", [], [], [])
    for stacked in (stack_views(tech, none), stack_views(none, tech)):
        for got, expected in zip(stacked, tech):
            np.testing.assert_array_equal(got, expected)
    assert len(stack_views(none, none)[0]) == 0
    with pytest.raises(ValueError, match="unique"):
        stack_views(tech, tech)


def test_two_sources_on_one_asset_are_weighted_by_precision():
    cov = pd.DataFrame(np.eye(3), index=list("ABC"), columns=list("ABC"))
    pi = pd.Series(0.0, index=list("ABC"))
    mu, _ = posterior(cov, pi, *stack_views(views("tech", ["A"], [0.03], [1.0]), views("news", ["A"], [-0.01], [0.5])), tau=1.0)
    assert mu["A"] == pytest.approx((1 * 0.03 + 2 * -0.01) / (1 + 1 + 2))    # prior, tech, news precision


@pytest.fixture(scope="module")
def conn(tmp_path_factory):
    """120 weeks of random prices and one scored statement every three weeks."""
    connection = connect(tmp_path_factory.mktemp("db") / "t.db")
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2019-01-01", "2021-12-31", name="date")
    tickers = [*ASSETS, "SPY"]
    upsert(connection, "assets", pd.DataFrame({"ticker": tickers, "asset_class": "sector"}))
    prices = 100 * (1 + pd.DataFrame(rng.normal(3e-4, 0.01, (len(days), len(tickers))), days, tickers)).cumprod()
    upsert(connection, "prices_daily", prices.reset_index().melt("date", var_name="ticker", value_name="adj_close"))
    upsert(connection, "macro_daily", pd.DataFrame({"date": days, "series": "DTB3", "value": 1.0}))
    released = pd.date_range("2018-12-05 19:00", "2021-12-31", freq="21D", tz="UTC")
    ids = [f"statement_{i}" for i in range(len(released))]
    upsert(connection, "documents", pd.DataFrame({
        "doc_id": ids, "doc_type": "statement", "meeting_date": released.strftime("%Y-%m-%d"),
        "released_at": released, "url": "u", "text": "t"}))
    upsert(connection, "doc_scores", pd.DataFrame({
        "doc_id": ids, "hawkish": 1, "dovish": 1, "neutral": 1, "irrelevant": 0,
        "stance": rng.normal(0, 0.3, len(ids)), "sent": rng.normal(0, 0.2, len(ids)),
        "models": "m", "fingerprint": "f"}))
    yield connection
    connection.close()


def test_strategies_give_valid_and_different_weights(conn):
    inp = Inputs(conn, CFG)
    nothing = pd.Series(0.0, index=ASSETS)
    t = next(d for d in inp.weekly.index[60:] if len(inp.views("tech", d)[1]) and len(inp.views("news", d)[1]))
    names = ["BL (no views)", "BL + technical views", "BL + news views", "BL + technical + news"]
    w = pd.DataFrame({name: STRATEGIES[name](inp)(t, nothing) for name in names})
    np.testing.assert_allclose(w.sum(), 1, atol=1e-6)
    assert (w.to_numpy() > -1e-8).all() and (w.to_numpy() < CFG.optimizer.w_max + 1e-6).all()
    assert w.T.round(6).drop_duplicates().shape[0] == 4
    used = inp.views_used()
    assert set(used["source"]) == {"tech", "news"}
    assert not used.duplicated(["decision_date", "source", "ticker"]).any()
    assert (used["decision_date"] == t).sum() == len(inp.views("news", t)[1]) + len(inp.views("tech", t)[1])


def test_future_documents_and_prices_do_not_change_the_weights(conn, tmp_path):
    t = Inputs(conn, CFG).weekly.index[-30]
    nothing = pd.Series(0.0, index=ASSETS)
    before = STRATEGIES["BL + technical + news"](Inputs(conn, CFG))(t, nothing)
    other = connect(tmp_path / "changed.db")
    conn.backup(other)
    after_cutoff = f"{t:%Y-%m-%d}T21:30:00Z"        # later than 16:00 in New York, winter or summer
    with other:
        n = other.execute("UPDATE doc_scores SET stance = 1, sent = -1 WHERE doc_id IN "
                          "(SELECT doc_id FROM documents WHERE released_at > ?)", [after_cutoff]).rowcount
        m = other.execute("UPDATE prices_daily SET adj_close = adj_close * (1 + 0.3 * abs(random() % 100) / 100.0) "
                          "WHERE date > ?", [f"{t:%Y-%m-%d}"]).rowcount
    assert n > 0 and m > 0
    after = STRATEGIES["BL + technical + news"](Inputs(other, CFG))(t, nothing)
    other.close()
    pd.testing.assert_series_equal(before, after)


def test_price_strategies_do_not_need_scores(conn, tmp_path):
    other = connect(tmp_path / "noscores.db")
    conn.backup(other)
    with other:
        other.execute("DELETE FROM doc_scores")
    inp = Inputs(other, CFG)
    t, nothing = inp.weekly.index[-5], pd.Series(0.0, index=ASSETS)
    assert STRATEGIES["BL + technical views"](inp)(t, nothing).sum() == pytest.approx(1)
    with pytest.raises(ValueError, match="nlp.score"):
        STRATEGIES["BL + news views"](inp)(t, nothing)
    other.close()


def test_view_counts():
    weeks = pd.DatetimeIndex(["2013-12-20", "2013-12-27", "2014-01-03"])
    used = pd.DataFrame({"decision_date": weeks[[0, 0, 1]], "source": ["news", "news", "tech"]})
    table = view_counts(used, weeks, n_assets=2)
    assert table.loc[(2013, "news")].tolist() == [2, 1, 2, 0.5]
    assert table.loc[(2014, "news"), "views"] == 0
