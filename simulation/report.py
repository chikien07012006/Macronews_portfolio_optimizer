"""Figures and LaTeX tables for the report, made from the files of ``simulation.experiment``
and, if present, ``simulation.ablation``.

    python -m simulation.report                  # reads reports/results, writes reports/figures, reports/tables

F1  cumulative value of 1 invested (log scale)
F2  drawdown from the running peak
F3  rolling 52-week Sharpe ratio and volatility
F4  weekly news features                                 (F4-F7, T3 need the ablation)
F5  Sharpe differences with 95% bootstrap intervals
F6  what the forecasts consist of: past average return and feature part
F7  Sharpe ratio with the real news against time-shifted news (placebo)
T1  performance metrics over the whole period
T2  calendar-year returns
T3  ablation: Sharpe ratio per period and number of views
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common.config import PROJECT_ROOT, load_config  # noqa: E402

MAIN = "BL + technical + news"
BENCHMARK = "SPY buy-and-hold"

# fixed categorical order (validated palette, light surface); the benchmark is neutral
COLORS = {
    "BL + technical + news": "#4a3aa7",
    "BL + technical views": "#2a78d6",
    "BL + news views": "#1baf7a",
    "BL (no views)": "#eb6834",
    "Markowitz": "#eda100",
    "Min variance": "#e34948",
    "Inverse volatility": "#008300",
    "Equal weight": "#e87ba4",
    "SPY buy-and-hold": "#5f5e5a",
}
SHORT = {
    "BL + technical + news": "BL+T+N",
    "BL + technical views": "BL+Tech",
    "BL + news views": "BL+News",
    "BL (no views)": "BL",
    "Markowitz": "Markowitz",
    "Min variance": "MinVar",
    "Inverse volatility": "InvVol",
    "Equal weight": "EW",
    "SPY buy-and-hold": "SPY",
}
# nine lines in one plot are unreadable: one panel per question
PANELS = {
    "Black-Litterman with different views": ["BL + technical + news", "BL + technical views",
                                             "BL + news views", "BL (no views)", BENCHMARK],
    "Against the baselines": ["BL + technical + news", "Markowitz", "Min variance",
                              "Inverse volatility", "Equal weight", BENCHMARK],
}
TEXT, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
WIDTH = 6.3  # inches, about \textwidth of an A4 article

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 8.5,
    "axes.titlesize": 9,
    "axes.labelsize": 8.5,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": TEXT,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": TEXT,
    "ytick.labelcolor": TEXT,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
})


# ---------------------------------------------------------------- data

def load_results(folder: Path) -> dict[str, pd.DataFrame]:
    read = lambda name: pd.read_csv(folder / name, index_col=0, parse_dates=True)  # noqa: E731
    return {
        "nav": read("nav_daily.csv"),
        "weekly": read("returns_weekly.csv"),
        "rf": read("rf_weekly.csv")["rf"],
        "metrics": pd.read_csv(folder / "metrics.csv", index_col=0),
    }


def order(columns) -> list[str]:
    known = [name for name in COLORS if name in columns]
    return known + [c for c in columns if c not in COLORS]


# ---------------------------------------------------------------- figures

def _style(name: str) -> dict:
    if name == MAIN:
        return {"color": COLORS[name], "linewidth": 1.5, "zorder": 5}
    if name == BENCHMARK:
        return {"color": COLORS[name], "linewidth": 1.1, "linestyle": (0, (4, 2)), "zorder": 4}
    return {"color": COLORS.get(name, MUTED), "linewidth": 1.0, "alpha": 0.9, "zorder": 3}


def _split_marker(ax, test_start: pd.Timestamp, index: pd.DatetimeIndex, label: bool = True) -> None:
    if not index[0] < test_start < index[-1]:
        return
    ax.axvline(test_start, color=MUTED, linewidth=0.8, linestyle=":", zorder=1)
    if label:
        trans = ax.get_xaxis_transform()
        ax.text(test_start, 1.0, "validation  ", transform=trans, ha="right", va="bottom",
                color=MUTED, fontsize=7.5)
        ax.text(test_start, 1.0, "  test", transform=trans, ha="left", va="bottom",
                color=MUTED, fontsize=7.5)


def panels(columns) -> dict[str, list[str]]:
    """Strategies of each panel that are available; other ones go to the last panel."""
    out = {title: [n for n in names if n in columns] for title, names in PANELS.items()}
    known = {n for names in PANELS.values() for n in names}
    out[list(out)[-1]] += [n for n in columns if n not in known]
    return {title: names for title, names in out.items() if set(names) - {MAIN, BENCHMARK}}


def _panel_figure(n: int, height: float):
    fig, axes = plt.subplots(n, 1, figsize=(WIDTH, height * n), sharex=True, squeeze=False)
    return fig, list(axes[:, 0])


def _panel_legend(ax) -> None:
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0, handlelength=1.8)


def _save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png")
    plt.close(fig)


def fig_cumulative(nav: pd.DataFrame, test_start, out: Path) -> None:
    groups = panels(nav.columns)
    growth = nav / nav.iloc[0]
    fig, axes = _panel_figure(len(groups), 2.5)
    for ax, (title, names) in zip(axes, groups.items()):
        for name in names:
            ax.plot(growth.index, growth[name], label=name, **_style(name))
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(mticker.LogLocator(base=10, subs=(1.0, 1.5, 2.0, 3.0, 4.0, 5.0)))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_ylabel("Value of 1 invested (log)")
        ax.set_title(title, loc="left", color=TEXT, pad=14)
        ax.margins(x=0.01)
        _split_marker(ax, test_start, growth.index)
        _panel_legend(ax)
    fig.tight_layout()
    _save(fig, out, "f1_cumulative_value")


def fig_drawdown(nav: pd.DataFrame, test_start, out: Path) -> None:
    groups = panels(nav.columns)
    dd = nav / nav.cummax() - 1
    fig, axes = _panel_figure(len(groups), 2.3)
    for ax, (title, names) in zip(axes, groups.items()):
        for name in names:
            ax.plot(dd.index, dd[name], label=name, **_style(name))
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
        ax.set_ylabel("Drawdown from peak")
        ax.set_title(title, loc="left", color=TEXT, pad=14)
        ax.margins(x=0.01)
        _split_marker(ax, test_start, dd.index)
        _panel_legend(ax)
    fig.tight_layout()
    _save(fig, out, "f2_drawdown")


def rolling_stats(weekly: pd.DataFrame, rf: pd.Series, window: int = 52
                  ) -> tuple[pd.DataFrame, pd.DataFrame]:
    excess = weekly.sub(rf.reindex(weekly.index), axis=0)
    roll = excess.rolling(window)
    sharpe = roll.mean() / roll.std() * np.sqrt(52)
    vol = weekly.rolling(window).std() * np.sqrt(52)
    return sharpe.dropna(how="all"), vol.dropna(how="all")


def fig_rolling(weekly: pd.DataFrame, rf: pd.Series, test_start, out: Path) -> None:
    names = next(iter(panels(weekly.columns).values()))
    sharpe, vol = rolling_stats(weekly[names], rf)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(WIDTH, 4.6), sharex=True)
    for name in names:
        ax1.plot(sharpe.index, sharpe[name], label=name, **_style(name))
        ax2.plot(vol.index, vol[name], label=name, **_style(name))
    ax1.axhline(0, color=MUTED, linewidth=0.8)
    ax1.set_ylabel("Sharpe ratio")
    ax1.set_title("Rolling 52-week Sharpe ratio", loc="left", color=TEXT)
    ax2.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    ax2.set_ylabel("Annualized volatility")
    ax2.set_title("Rolling 52-week volatility", loc="left", color=TEXT)
    for ax in (ax1, ax2):   # split line only: the panel titles sit where the labels would
        ax.margins(x=0.01)
        _split_marker(ax, test_start, sharpe.index, label=False)
    _panel_legend(ax1)
    fig.tight_layout()
    _save(fig, out, "f3_rolling_sharpe_volatility")


# ---------------------------------------------------------------- ablation figures

FEATURE_TITLES = {
    "STANCE": "STANCE: hawkish (+) or dovish (-) tone",
    "D_STANCE": "D_STANCE: change since the previous document",
    "SENT": "SENT: positive (+) or negative (-) description of the economy",
}
PERIOD_TITLES = {"validation": "Validation 2013-2017", "test": "Test 2018-2023"}
PLACEBO_COLOR = "#a9a79f"


def fig_news_features(news: pd.DataFrame, test_start, out: Path) -> None:
    fig, axes = _panel_figure(len(news.columns), 1.45)
    limit = np.ceil(news.abs().to_numpy().max())
    for ax, name in zip(axes, news.columns):
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.fill_between(news.index, news[name], 0, color=COLORS[MAIN], alpha=0.12, linewidth=0)
        ax.plot(news.index, news[name], color=COLORS[MAIN], linewidth=1.3)
        ax.set_ylim(-limit, limit)
        ax.set_ylabel("z-score")
        ax.set_title(FEATURE_TITLES.get(name, name), loc="left", color=TEXT)
        ax.margins(x=0.01)
        _split_marker(ax, test_start, news.index, label=False)
    fig.tight_layout()
    _save(fig, out, "f4_news_features")


def fig_differences(differences: pd.DataFrame, out: Path) -> None:
    periods = [p for p in PERIOD_TITLES if p in set(differences["period"])]
    labels = list(dict.fromkeys(zip(differences["variant"], differences["reference"])))
    fig, axes = plt.subplots(1, len(periods), figsize=(WIDTH + 0.6, 0.33 * len(labels) + 1.0),
                             sharey=True, sharex=True, squeeze=False)
    for ax, period in zip(axes[0], periods):
        d = differences[differences["period"] == period].set_index(["variant", "reference"]).loc[labels]
        y = np.arange(len(labels))
        ax.axvline(0, color=MUTED, linewidth=1.0)
        ax.hlines(y, d["low"], d["high"], color=COLORS["BL + technical views"], linewidth=2)
        ax.plot(d["difference"], y, "o", color=COLORS["BL + technical views"], markersize=7,
                markeredgecolor="white", markeredgewidth=1.2)
        ax.set_title(PERIOD_TITLES[period], loc="left", color=TEXT)
        ax.set_xlabel("Sharpe difference, 95% interval")
        ax.grid(axis="y", visible=False)
    axes[0][0].set_yticks(y, [f"{v}  vs  {r}" for v, r in labels])
    axes[0][0].invert_yaxis()
    fig.tight_layout()
    _save(fig, out, "f5_sharpe_differences")


def fig_forecast_parts(parts: pd.DataFrame, test_start, out: Path) -> None:
    titles = {"tech": "Technical forecasts", "news": "News forecasts"}
    fig, axes = _panel_figure(2, 2.0)
    for ax, (source, title) in zip(axes, titles.items()):
        p = parts[parts["source"] == source].set_index("decision_date")
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.plot(p.index, p["mean"], color="#eb6834", linewidth=1.8, label="Past average return")
        ax.plot(p.index, p["signal"], color="#2a78d6", linewidth=1.2, label="Added by the features")
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
        ax.set_ylabel("4-week return")
        ax.set_title(f"{title}, average over the ETFs", loc="left", color=TEXT)
        ax.margins(x=0.01)
        _split_marker(ax, test_start, p.index, label=False)
    low, high = min(a.get_ylim()[0] for a in axes), max(a.get_ylim()[1] for a in axes)
    for ax in axes:
        ax.set_ylim(low, high)
    _panel_legend(axes[0])
    fig.tight_layout()
    _save(fig, out, "f6_forecast_parts")


def fig_placebo(placebo: pd.DataFrame, metrics: pd.DataFrame, out: Path) -> None:
    periods = [p for p in PERIOD_TITLES if p in set(placebo["period"])]
    fig, axes = plt.subplots(1, len(periods), figsize=(WIDTH, 2.6), sharey=True, squeeze=False)
    for ax, period in zip(axes[0], periods):
        fake = placebo.loc[placebo["period"] == period, "sharpe"]
        m = metrics[metrics["period"] == period].set_index("variant")["sharpe"]
        ax.hist(fake, bins=12, color=PLACEBO_COLOR, edgecolor="white", linewidth=1.2)
        for name, color, level in (("Technical + news", COLORS[MAIN], 0.93),
                                   ("Technical", COLORS["BL + technical views"], 0.81)):
            ax.axvline(m[name], ymax=level, color=color, linewidth=2)
            label = "Real news" if name != "Technical" else "No news"
            ax.annotate(f"{label} {m[name]:.2f}", (m[name], level - 0.03), xytext=(4, 0),
                        xycoords=ax.get_xaxis_transform(), textcoords="offset points", va="center", color=TEXT, fontsize=8)
        low, high = ax.get_xlim()
        ax.set_xlim(low, high + 0.25 * (high - low))
        ax.set_title(PERIOD_TITLES[period], loc="left", color=TEXT)
        ax.set_xlabel("Sharpe ratio")
        ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    axes[0][0].set_ylim(0, axes[0][0].get_ylim()[1] * 1.34)      # shared; room for the labels
    axes[0][0].set_ylabel("Number of placebo runs")
    fig.tight_layout()
    _save(fig, out, "f7_placebo")


# ---------------------------------------------------------------- tables

METRIC_COLUMNS = [  # (metrics.csv column, header, kind, better)
    ("ann_return", "Return", "pct", "max"),
    ("ann_vol", "Volatility", "pct", "min"),
    ("sharpe", "Sharpe", "num", "max"),
    ("sortino", "Sortino", "num", "max"),
    ("max_drawdown", "Max DD", "pct", "min"),
    ("cvar_95", "CVaR 95\\%", "pct", "min"),
    ("ann_turnover", "Turnover", "num", "min"),
]


def _fmt(value: float, kind: str) -> str:
    if pd.isna(value):
        return "--"
    return f"{100 * value:.1f}" if kind == "pct" else f"{value:.2f}"


def table_metrics(metrics: pd.DataFrame, period: str, out: Path) -> None:
    names = order(metrics.index)
    m = metrics.loc[names]
    out.mkdir(parents=True, exist_ok=True)
    m.to_csv(out / "t1_metrics.csv")

    best = {}
    for col, _, kind, better in METRIC_COLUMNS:
        candidates = m[col].drop(BENCHMARK, errors="ignore")
        best[col] = candidates.idxmax() if better == "max" else candidates.idxmin()

    header = " & ".join(["Strategy"] + [h for _, h, _, _ in METRIC_COLUMNS])
    rows = []
    for name in names:
        cells = []
        for col, _, kind, _ in METRIC_COLUMNS:
            text = _fmt(m.loc[name, col], kind)
            cells.append(f"\\textbf{{{text}}}" if best[col] == name else text)
        if name == BENCHMARK:
            rows.append("\\midrule")
        rows.append(" & ".join([name] + cells) + " \\\\")

    tex = "\n".join([
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        f"\\caption{{Performance of the main method and the baselines, weekly rebalancing, "
        f"{period}. Return, volatility, maximum drawdown and weekly CVaR in \\%; "
        f"turnover is the annual sum of $\\lVert w - \\tilde w \\rVert_1$. "
        f"Best value among the strategies (excluding SPY) in bold.}}",
        "\\label{tab:metrics}",
        "\\begin{tabular}{l" + "r" * len(METRIC_COLUMNS) + "}",
        "\\toprule",
        header + " \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])
    (out / "t1_metrics.tex").write_text(tex + "\n")


def calendar_year_returns(nav: pd.DataFrame) -> pd.DataFrame:
    year_end = nav.groupby(nav.index.year).last()
    start = nav.iloc[0]
    previous = pd.concat([start.to_frame().T, year_end.iloc[:-1]])
    previous.index = year_end.index
    return year_end / previous - 1


def table_annual(nav: pd.DataFrame, out: Path) -> None:
    names = order(nav.columns)
    annual = calendar_year_returns(nav[names])
    annual.to_csv(out / "t2_annual_returns.csv")

    header = " & ".join(["Year"] + [SHORT.get(n, n) for n in names])
    rows = []
    for year, row in annual.iterrows():
        best = row.drop(BENCHMARK, errors="ignore").idxmax()
        cells = [f"\\textbf{{{_fmt(v, 'pct')}}}" if n == best else _fmt(v, "pct")
                 for n, v in row.items()]
        rows.append(" & ".join([str(year)] + cells) + " \\\\")

    legend = "; ".join(f"{SHORT[n]} = {n}" for n in names if n in SHORT and SHORT[n] != n)
    tex = "\n".join([
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        f"\\caption{{Calendar-year returns (\\%), after transaction costs. Best strategy of "
        f"each year (excluding SPY) in bold. {legend}.}}",
        "\\label{tab:annual}",
        "\\begin{tabular}{l" + "r" * len(names) + "}",
        "\\toprule",
        header + " \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])
    (out / "t2_annual_returns.tex").write_text(tex + "\n")


def table_ablation(metrics: pd.DataFrame, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    periods = [p for p in PERIOD_TITLES if p in set(metrics["period"])]
    columns = [("ann_return", "Return", "pct"), ("ann_vol", "Vol.", "pct"), ("sharpe", "Sharpe", "num"),
               ("news_views", "News views", "int")]
    wide = metrics.pivot(index="variant", columns="period", values=[c for c, _, _ in columns])
    wide = wide.loc[list(dict.fromkeys(metrics["variant"]))]
    flat = pd.DataFrame({f"{p}_{c}": wide[(c, p)] for p in periods for c, _, _ in columns})
    flat.to_csv(out / "t3_ablation.csv")

    group = metrics.drop_duplicates("variant").set_index("variant")["group"]
    rows, previous = [], None
    for name, row in flat.iterrows():
        if previous is not None and group[name] != previous:
            rows.append("\\midrule")
        previous = group[name]
        cells = [f"{row[f'{p}_{c}']:.0f}" if kind == "int" else _fmt(row[f"{p}_{c}"], kind)
                 for p in periods for c, _, kind in columns]
        rows.append(" & ".join([name.replace("_", "\\_"), *cells]) + " \\\\")
    n = len(columns)
    spans = " & ".join(f"\\multicolumn{{{n}}}{{c}}{{{PERIOD_TITLES[p].replace('-', '--')}}}" for p in periods)
    tex = "\n".join([
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\caption{Ablation of the views. Return and volatility in \\% per year. Variants "
        "``Without'' use technical and news views with one news feature left out; ``mean removed'' "
        "replaces each asset's average past return in the forecast by the equilibrium return.}",
        "\\label{tab:ablation}",
        "\\begin{tabular}{l" + "r" * (n * len(periods)) + "}",
        "\\toprule",
        " & " + spans + " \\\\",
        " & ".join(["Views", *[h for _ in periods for _, h, _ in columns]]) + " \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])
    (out / "t3_ablation.tex").write_text(tex + "\n")


def ablation_outputs(root: Path, test_start) -> bool:
    """Figures F4-F7 and table T3. Returns False when the ablation has not been run."""
    folder = root / "results"
    if not (folder / "ablation_metrics.csv").exists():
        return False
    metrics = pd.read_csv(folder / "ablation_metrics.csv")
    fig_news_features(pd.read_csv(folder / "news_features.csv", index_col=0, parse_dates=True),
                      test_start, root / "figures")
    fig_differences(pd.read_csv(folder / "ablation_sharpe_differences.csv"), root / "figures")
    fig_forecast_parts(pd.read_csv(folder / "ablation_forecast_parts.csv", parse_dates=["decision_date"]),
                       test_start, root / "figures")
    if (folder / "ablation_placebo.csv").exists():
        fig_placebo(pd.read_csv(folder / "ablation_placebo.csv"), metrics, root / "figures")
    table_ablation(metrics, root / "tables")
    return True


# ---------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Figures and LaTeX tables for the report.")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports"),
                        help="folder that contains results/ (figures/ and tables/ are written here)")
    args = parser.parse_args(argv)
    root = Path(args.out)

    data = load_results(root / "results")
    nav, weekly, rf = data["nav"], data["weekly"], data["rf"]
    test_start = pd.Timestamp(cfg.periods.test_start)
    period = f"{weekly.index[0]:%d/%m/%Y}--{weekly.index[-1]:%d/%m/%Y}"

    fig_cumulative(nav, test_start, root / "figures")
    fig_drawdown(nav, test_start, root / "figures")
    fig_rolling(weekly, rf, test_start, root / "figures")
    table_metrics(data["metrics"], period, root / "tables")
    table_annual(nav, root / "tables")
    if not ablation_outputs(root, test_start):
        print("no ablation results found: F4-F7 and T3 skipped (run python -m simulation.ablation)")
    print(f"figures -> {root / 'figures'}\ntables  -> {root / 'tables'}")


if __name__ == "__main__":
    main()
