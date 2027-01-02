"""Weekly news features: turn the scores of FOMC documents into three numbers per week.

    python -m nlp.news_features                             # print the features, nothing is stored
    python -m nlp.news_features --week 2022-06-17           # how the numbers of one week arise

For every decision week t and each score (STANCE, D_STANCE, SENT):

    week of a document   first decision date whose 16:00 ET cut-off is at or after its release
    value(t)   weighted mean over the documents of the last 8 weeks (week t included),
               weight = 0.5 ** (age in days / 14), age measured at the cut-off of week t
    z(t)       (value(t) - mean) / std of the 156 weeks before t; week t itself is not included

The numbers are the same for every ETF; each ETF's own Ridge learns its own reaction. Window
lengths come from ``cfg.news``.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from common.calendar import assign_week, decision_cutoffs
from common.config import Config, load_config
from data_pipeline.database import connect
from data_pipeline.market_data import weekly_returns
from nlp.score import load_scores

# feature name -> column of load_scores
FEATURES = {"STANCE": "stance", "D_STANCE": "d_stance", "SENT": "sent"}


def extend_back(decisions: pd.DatetimeIndex, first: pd.Timestamp) -> pd.DatetimeIndex:
    """Add plain Fridays before the first decision date, back to the week of ``first``.

    Prices start in 2009 and documents in 2006. The earlier weeks only supply the history for
    the z-scores; no trade is decided on them, so a holiday on one of these Fridays is harmless.
    """
    decisions = pd.DatetimeIndex(decisions)
    fridays = pd.date_range(first.tz_localize(None).normalize(), decisions[0], freq="W-FRI")
    # the week of decisions[0] is already covered, also when it ends on a Thursday
    fridays = fridays[fridays < decisions[0] - pd.Timedelta(days=3)]
    return fridays.append(decisions).rename("decision_date")


def document_weights(scores: pd.DataFrame, weeks: pd.DatetimeIndex, cfg: Config) -> pd.DataFrame:
    """Weight of every document (columns) in every week (rows); 0 when it is not used.

    A document has weight 0 before its own week, so nothing unpublished can enter.
    """
    tz, cutoff = cfg.calendar.timezone, cfg.calendar.cutoff
    week = assign_week(scores["released_at"], weeks, tz, cutoff)
    known = week.notna().to_numpy()                     # released before the last cut-off
    scores, position = scores[known], weeks.get_indexer(week[known])

    weeks_ago = np.arange(len(weeks))[:, None] - position[None, :]
    used = (weeks_ago >= 0) & (weeks_ago < cfg.news.lookback_weeks)
    cutoffs = decision_cutoffs(weeks, tz, cutoff)
    released = pd.DatetimeIndex(scores["released_at"])
    age_days = np.column_stack([(cutoffs - r) / pd.Timedelta(days=1) for r in released])
    weights = np.zeros(used.shape)
    weights[used] = 0.5 ** (age_days[used] / cfg.news.half_life_days)
    return pd.DataFrame(weights, index=weeks, columns=pd.Index(scores["doc_id"]))


def weekly_values(scores: pd.DataFrame, weeks: pd.DatetimeIndex, cfg: Config) -> pd.DataFrame:
    """Weighted mean of the recent documents per week; NaN when there is none."""
    weights = document_weights(scores, weeks, cfg)
    by_doc = scores.set_index("doc_id").loc[weights.columns]
    out = {}
    for name, column in FEATURES.items():
        has_score = by_doc[column].notna().to_numpy()   # the first document has no change yet
        w = weights.to_numpy()[:, has_score]
        total = w.sum(axis=1)
        out[name] = (w @ by_doc.loc[has_score, column].to_numpy()) / np.where(total > 0, total, np.nan)
    return pd.DataFrame(out, index=weeks)


def past_zscore(values: pd.DataFrame, window: int) -> pd.DataFrame:
    """Standardize each week by the ``window`` weeks before it; NaN until the window is full."""
    past = values.shift(1).rolling(window)
    std = past.std()
    return (values - past.mean()) / std.where(std > 1e-12)


def weekly_news(scores: pd.DataFrame, decisions: pd.DatetimeIndex, cfg: Config) -> pd.DataFrame:
    """z-scored STANCE, D_STANCE and SENT, one row per decision date."""
    decisions = pd.DatetimeIndex(decisions)
    weeks = extend_back(decisions, scores["released_at"].min())
    return past_zscore(weekly_values(scores, weeks, cfg), cfg.news.zscore_weeks).loc[decisions]


def news_features(scores: pd.DataFrame, decisions: pd.DatetimeIndex, assets: list[str],
                  cfg: Config) -> pd.DataFrame:
    """The weekly numbers repeated for every asset, in the format of ``technical_features``:
    indexed by (decision_date, ticker), rows with missing history dropped."""
    weekly = weekly_news(scores, decisions, cfg).dropna()
    index = pd.MultiIndex.from_product([weekly.index, assets], names=["decision_date", "ticker"])
    return pd.DataFrame(np.repeat(weekly.to_numpy(), len(assets), axis=0),
                        index=index, columns=weekly.columns)


def _explain(scores: pd.DataFrame, decisions: pd.DatetimeIndex, t: pd.Timestamp, cfg: Config) -> None:
    weeks = extend_back(decisions, scores["released_at"].min())
    weights = document_weights(scores, weeks, cfg).loc[t]
    used = weights[weights > 0]
    docs = scores.set_index("doc_id").loc[used.index, ["released_at", *FEATURES.values()]]
    docs["released_at"] = docs["released_at"].dt.strftime("%Y-%m-%d %H:%M")
    docs.insert(1, "weight", used)
    print(f"\nDocuments used in the week of {t:%Y-%m-%d}")
    print(docs.to_string(float_format=lambda x: f"{x:+.3f}"))
    values = weekly_values(scores, weeks, cfg)
    past = values.shift(1).rolling(cfg.news.zscore_weeks)
    table = pd.DataFrame({"value": values.loc[t], "past mean": past.mean().loc[t],
                          "past std": past.std().loc[t],
                          "z": weekly_news(scores, decisions, cfg).loc[t]})
    print("\n" + table.to_string(float_format=lambda x: f"{x:+.3f}"))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Show the weekly news features.")
    parser.add_argument("--week", help="explain the numbers of the week containing this date")
    parser.add_argument("--db", default=None, help="SQLite path (default: data/macronews.db)")
    args = parser.parse_args(argv)

    cfg = load_config()
    conn = connect(args.db)
    try:
        scores, decisions = load_scores(conn), weekly_returns(conn).index
    finally:
        conn.close()

    if args.week:
        pos = decisions.searchsorted(pd.Timestamp(args.week))
        if pos == len(decisions):
            parser.error(f"{args.week} is after the last decision date {decisions[-1]:%Y-%m-%d}")
        _explain(scores, decisions, decisions[pos], cfg)
        return

    weekly = weekly_news(scores, decisions, cfg)
    complete = weekly.dropna()
    print("Average z-score per year")
    print(complete.groupby(complete.index.year).mean().rename_axis("year")
          .to_string(float_format=lambda x: f"{x:+.2f}"))
    print("\nLast 5 weeks")
    print(complete.tail().to_string(float_format=lambda x: f"{x:+.2f}"))
    gaps = weekly.loc[complete.index[0]:].isna().any(axis=1).sum()
    before = (complete.index < pd.Timestamp(cfg.periods.validation_start)).sum()
    print(f"\n{len(complete)} complete weeks from {complete.index[0]:%Y-%m-%d} "
          f"to {complete.index[-1]:%Y-%m-%d}, {gaps} missing in between")
    need = cfg.views.min_train_weeks + cfg.views.horizon_weeks
    print(f"{'OK     ' if before >= need else 'PROBLEM'} {before} weeks before "
          f"{cfg.periods.validation_start}, the Ridge needs {need}")


if __name__ == "__main__":
    main()
