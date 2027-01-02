import numpy as np
import pandas as pd
import pytest

from common.config import load_config
from nlp.news_features import (document_weights, extend_back, news_features, past_zscore, weekly_news,
                               weekly_values)

CFG = load_config(overrides={"news.zscore_weeks": 10})
WEEKS = pd.date_range("2020-01-03", periods=80, freq="W-FRI", name="decision_date")


def make_scores(rows):
    """rows: (release time in New York, stance, d_stance, sent)"""
    out = pd.DataFrame(rows, columns=["released_at", "stance", "d_stance", "sent"])
    out["released_at"] = pd.to_datetime(out["released_at"]).dt.tz_localize("America/New_York")
    out.insert(0, "doc_id", [f"doc{i}" for i in range(len(out))])
    return out


def random_scores(n=40, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.Timestamp("2020-01-02 14:00") + pd.to_timedelta(np.arange(n) * 13, unit="D")
    return make_scores([(d, *rng.normal(0, 0.3, 3)) for d in days])


def test_several_documents_are_averaged_by_age():
    # at the cut-off of 2020-03-27 16:00 the documents are 1, 3 and 28 days old
    scores = make_scores([("2020-02-28 15:00", 0.0, 0.1, 0.0),
                          ("2020-03-24 16:00", -0.2, 0.1, 0.0),
                          ("2020-03-26 16:00", -0.6, 0.1, 0.3)])
    t = pd.Timestamp("2020-03-27")
    w = 0.5 ** (np.array([28 + 0 / 24, 3, 1]) / 14)
    got = weekly_values(scores, WEEKS, CFG).loc[t]
    # 28 February 15:00 EST is 16:00 EDT: exactly 28 days despite the clock change
    assert got["STANCE"] == pytest.approx((w @ [0.0, -0.2, -0.6]) / w.sum())
    assert got["D_STANCE"] == pytest.approx(0.1)
    assert got["SENT"] == pytest.approx(w[2] * 0.3 / w.sum())


def test_cutoff_and_lookback():
    scores = make_scores([("2020-02-07 16:00", 1.0, 0.0, 0.0),      # at the cut-off: this week
                          ("2020-02-07 16:01", 1.0, 0.0, 0.0)])     # one minute later: next week
    used = document_weights(scores, WEEKS, CFG) > 0
    assert used.index[used["doc0"]][[0, -1]].tolist() == [pd.Timestamp("2020-02-07"), pd.Timestamp("2020-03-27")]
    assert used.index[used["doc1"]][0] == pd.Timestamp("2020-02-14")
    assert used.sum().tolist() == [8, 8]


def test_week_without_recent_documents_is_missing():
    values = weekly_values(make_scores([("2020-02-05 14:00", 0.5, np.nan, 0.1)]), WEEKS, CFG)
    assert values["STANCE"].notna().sum() == 8
    assert values["D_STANCE"].isna().all()          # the first document has no change yet


def test_zscore_uses_only_earlier_weeks():
    x = pd.DataFrame({"a": [1.0, 2.0, 3.0, 10.0, 4.0]})
    z = past_zscore(x, 3)["a"]
    assert z[:3].isna().all()
    assert z[3] == pytest.approx((10 - 2) / 1)      # mean 2 and std 1 of 1, 2, 3
    assert past_zscore(pd.DataFrame({"a": [1.0] * 6}), 3)["a"].isna().all()


def test_future_documents_do_not_change_earlier_features():
    scores = random_scores()
    full = weekly_news(scores, WEEKS, CFG)
    assert full.notna().any().all()
    cutoffs = (WEEKS + pd.Timedelta(hours=16)).tz_localize("America/New_York")
    for p in range(12, len(WEEKS), 7):
        known = scores[scores["released_at"] <= cutoffs[p]]
        pd.testing.assert_frame_equal(weekly_news(known, WEEKS[:p + 1], CFG), full.iloc[:p + 1], check_freq=False)
        changed = scores.copy()
        changed.loc[changed["released_at"] > cutoffs[p], ["stance", "d_stance", "sent"]] = 99.0
        pd.testing.assert_frame_equal(weekly_news(changed, WEEKS, CFG).iloc[:p + 1], full.iloc[:p + 1])


def test_history_before_the_first_price_is_used():
    decisions = WEEKS[40:]
    scores = random_scores()
    weeks = extend_back(decisions, scores["released_at"].min())
    assert weeks.equals(WEEKS)
    # documents start 40 weeks earlier, so the first decision week already has its z-score
    pd.testing.assert_frame_equal(weekly_news(scores, decisions, CFG),
                                  weekly_news(scores, WEEKS, CFG).loc[decisions], check_freq=False)


def test_extend_back_does_not_repeat_a_holiday_week():
    decisions = pd.DatetimeIndex(["2020-04-09", "2020-04-17"])      # Good Friday week ends on Thursday
    weeks = extend_back(decisions, pd.Timestamp("2020-03-25 14:00", tz="America/New_York"))
    assert weeks.strftime("%m-%d").tolist() == ["03-27", "04-03", "04-09", "04-17"]


def test_every_asset_gets_the_same_numbers():
    scores = random_scores()
    out = news_features(scores, WEEKS, ["TLT", "XLF"], CFG)
    assert out.index.names == ["decision_date", "ticker"]
    assert list(out.columns) == ["STANCE", "D_STANCE", "SENT"] and out.notna().all().all()
    pd.testing.assert_frame_equal(out.xs("TLT", level="ticker"), out.xs("XLF", level="ticker"))
    pd.testing.assert_frame_equal(out.xs("TLT", level="ticker"), weekly_news(scores, WEEKS, CFG).dropna(), check_freq=False)
