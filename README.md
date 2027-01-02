# MacroNews Portfolio Lab

**Does the language of the Federal Reserve help a portfolio beyond what prices already say?**

A weekly portfolio simulator for U.S. sector ETFs, Treasury bonds and gold. It reads 18 years of
Federal Open Market Committee (FOMC) statements and minutes with pre-trained language models,
turns them into return forecasts, and combines those with price-based forecasts in a
Black–Litterman portfolio. Every step sees only what was public at that moment.

*COMP3090 Course-related Project 2, VinUniversity.*

> Educational research tool. It replays historical data only, performs no live or paper trading,
> and is not investment advice.

**Contents:** [Findings](#findings) · [How it works](#how-it-works) · [Getting started](#getting-started) ·
[Experiments](#experiments) · [Limitations](#limitations) · [Future work](#future-work) ·
[Repository](#repository)

## Findings

**News views did not improve the portfolio in either period, and the data cannot rule out a small
effect in either direction.**

| Views in Black–Litterman | Sharpe 2013–2017 | Sharpe 2018–2023 | Return 2018–2023 | Max. drawdown 2018–2023 |
|---|---:|---:|---:|---:|
| None | 1.35 | 0.41 | 7.2% | 27.4% |
| Technical | 1.32 | **0.48** | **8.6%** | **26.5%** |
| News | 1.23 | 0.38 | 7.2% | 36.7% |
| Technical + news | 1.23 | 0.38 | 7.2% | 36.7% |

Return is per year and after costs. Adding news to technical views changes the Sharpe ratio by
−0.09 (95% interval −0.22 to 0.07) in 2013–2017 and by −0.10 (−0.34 to 0.23) in 2018–2023.

![Growth of one dollar](reports/figures/f1_cumulative_value.png)

### Why the news did not help

1. **The features add no measurable forecasting power.** Measured against each ETF's own past
   average return, the news forecasts have an out-of-sample R² of −0.07 (2013–2017) and
   about 0 (2018–2023). The technical forecasts do no better (−0.04 and about 0).
2. **Many news views are not about news.** A large part of each view is the ETF's average past
   return, which the regression intercept carries: 67% of an average news view in 2013–2017
   and 44% in 2018–2023. All 152 news views of the first period are positive.
3. **One episode dominates.** The regressions learned that a dovish Fed is followed by rising
   sector ETFs. The Fed turned dovish in 2019, so the news views turned optimistic (271 of the
   603 views fall in that year) and the portfolio had sold all bonds and gold by February 2020.
   It then lost 36.7% in the Covid crash, against 26.5% with technical views only. In 2018 the same
   rule had helped: −0.5% against −3.5%.

![What the forecasts consist of](reports/figures/f6_forecast_parts.png)

4. **Real news does no better than misdated news.** As a placebo, the news series was shifted to wrong dates
   50 times. In 2013–2017, 37 of the 50 placebos had a higher Sharpe ratio than the real news (1.23, placebo
   average 1.27); in 2018–2023 all 50 did (0.38, placebo average 0.47). The last result
   probably reflects the Covid episode, so it does not show that Fed text is harmful in general.

![Real news against misdated news](reports/figures/f7_placebo.png)

None of the other eight strategies beats holding SPY on return or Sharpe ratio over 2013–2023
(13.3% per year, Sharpe 0.78). The full table is in
[reports/tables/t1_metrics.csv](reports/tables/t1_metrics.csv).

## How it works

```mermaid
flowchart LR
    subgraph once["Prepare once"]
        A["FOMC statements<br/>and minutes"] --> B["Sentences"]
        B --> C["RoBERTa: hawkish / dovish<br/>FinBERT: positive / negative"]
        C --> D[("SQLite")]
        E["ETF prices, T-bill rate"] --> D
    end
    subgraph weekly["Repeat every week t"]
        F["News features<br/>STANCE, D_STANCE, SENT"] --> H["One Ridge per ETF<br/>and source"]
        G["Price features<br/>MOM, REV, VOL"] --> H
        H --> I["Views<br/>P, q, Ω"]
        I --> J["Black–Litterman"]
        K["Ledoit–Wolf risk,<br/>equilibrium returns"] --> J
        J --> L["Long-only optimizer"]
        L --> M["Trade at the<br/>next close"]
    end
    D --> F
    D --> G
    D --> K
```

**1. From text to three numbers per document.** 293 documents (149 statements, 144 minutes, 2006–2023)
are split into 32,342 sentences. Two pre-trained models label each sentence; nothing is trained on
returns here.

| Feature | Definition | Question |
|---|---|---|
| `STANCE` | (hawkish − dovish) / policy-related sentences | Does the Fed lean towards tightening? |
| `D_STANCE` | `STANCE` minus that of the previous document of the same type | Has the tone changed? |
| `SENT` | mean of P(positive) − P(negative) | Is the economy described as good or bad? |

**2. From documents to weeks.** Each week uses the documents of the last 8 weeks, with a weight that
halves every 14 days, and compares the result with the 156 weeks before it (z-score).

![Weekly news features](reports/figures/f4_news_features.png)

**3. From features to views.** For every ETF, a Ridge regression forecasts the excess return of the next
four weeks. It is refitted every week on all weeks whose outcome is already known. A forecast *q*
becomes a view only if |*q*| > 0.5σ, where σ is the regression's out-of-fold error; the same error sets how
strongly Black–Litterman trusts the view.

**4. From views to trades.** Black–Litterman blends the views with equilibrium returns. A long-only
optimizer (at most 30% per ETF, penalty on turnover) sets the weights, which are traded at the close of
the next trading day at a cost of 5 basis points.

**No look-ahead.** Look-ahead bias is the main failure mode of a backtest, so each rule below has unit tests:

- prices are used up to the close of the decision day, documents up to 16:00 New York time;
- minutes count from their release, about three weeks after the meeting, not from the meeting date;
- a week enters the training data only after its four-week outcome is known;
- changing future prices or documents leaves today's weights unchanged.

## Getting started

Requires Python 3.11 or newer. Run everything from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-nlp.txt     # includes requirements.txt; adds PyTorch and Transformers
pytest
```

**Build the database** `data/macronews.db` (needs internet; every command can be repeated safely):

```bash
python -m data_pipeline.download_market  # ETF prices, Yahoo Finance
python -m data_pipeline.download_fred    # 3-month T-bill rate, FRED
python -m data_pipeline.download_fomc    # statements and minutes, federalreserve.gov (about 1 min)
python -m nlp.score                      # score all sentences (about 6 min on an M1 Pro; 1.9 GB of models)
```

**Reproduce the results:**

```bash
python -m simulation.experiment          # nine strategies, 2013-2023
python -m simulation.ablation            # ablations, placebo, bootstrap (about 10 min, 4 processes)
python -m simulation.report              # figures and tables in reports/
```

**Look inside one step:**

```bash
python -m nlp.preprocess --doc minutes_20130130       # clean sentences of a document
python -m nlp.score --show statement_20220615         # label of every sentence
python -m nlp.news_features --week 2022-06-17         # how the three numbers of a week arise
```

All parameters are in [config.yaml](config.yaml) and can be overridden in code with
`load_config(overrides={"optimizer.w_max": 0.25})`. Data paths can be set in `.env`
(see `.env.example`).

## Experiments

2013–2017 is the validation period and 2018–2023 the test period. The news settings and the list of
experiments were fixed before the news strategies were run on the test period.

| Strategy | Role |
|---|---|
| BL + technical + news | Full method |
| BL + technical views, BL + news views | One source of views each |
| BL (no views) | Equilibrium returns only; shows what views add |
| Markowitz | Historical mean returns instead of Black–Litterman |
| Minimum variance, inverse volatility, equal weight | Baselines without return forecasts |
| SPY buy-and-hold | The market |

| Ablation | Question |
|---|---|
| Sources | What does each source of views add? |
| Leave one feature out | Which of the three news features matters? |
| Mean removed | What remains if views contain only what the features say? |
| Placebo | Does news shifted to the wrong dates do as well as the real news? |

![Sharpe differences with bootstrap intervals](reports/figures/f5_sharpe_differences.png)

Every 95% interval includes zero (stationary bootstrap, mean block of 8 weeks, 5,000 resamples).
Leaving out `D_STANCE` gives the largest gain in 2013–2017 (+0.15, p = 0.07), but almost none in
2018–2023 (+0.02). All values are in
[reports/tables/t3_ablation.csv](reports/tables/t3_ablation.csv).

![Drawdown from the previous peak](reports/figures/f2_drawdown.png)

## Limitations

- **The test period is not untouched.** The price-based strategies were already run on 2018–2023 in November,
  before the news views existed.
- **Little evidence.** There are about 16 documents a year, and consecutive four-week outcomes overlap.
  A moderate real effect would not be detected.
- **Mild look-ahead in the text model.** The stance model was trained on Fed minutes from 1996–2024. It learned
  to read sentences, not to predict prices, but the effect was not measured.
- **Labelling errors.** The stance model is right on 77% of its authors' 150 test sentences. It was trained on
  minutes only and scores statements as more dovish, which makes `STANCE` jump when a new document
  arrives, most visibly in 2010–2014.
- **Simplified view errors.** Errors of news and technical views are treated as independent although both predict
  the same returns, so Black–Litterman is too confident when they agree.
- **Path dependence.** The turnover penalty keeps portfolios near their previous weights. Two strategies with
  identical views from 2018 on can still differ, so small Sharpe differences mean little.
- **Untuned settings.** The Ridge penalty, the view threshold and the turnover penalty were not optimized.

## Future work

- Measure the **surprise** in a document relative to market expectations (for example federal funds futures)
  instead of its tone.
- Standardize statements and minutes separately, and add topics such as inflation and employment.
- Add news about individual sectors, which would give each ETF its own signal.
- Remove the average past return from the views, and test horizons shorter than four weeks.
- Estimate the correlation between the errors of the two sources of views.

## Repository

```
├── config.yaml       all experiment parameters
├── common/           configuration, weekly decision calendar
├── data_pipeline/    downloads and SQLite storage
├── nlp/              sentence cleaning, scoring, weekly news features
├── optimization/     risk model, Black–Litterman, optimizer, baselines
├── simulation/       views, strategies, backtest, ablation, report
├── reports/          generated results, figures and tables
├── tests/            pytest suite
├── data/             local database (not in git)
└── docs/             project description and proposal
```

Each package has its own README: [common](common/README.md), [data_pipeline](data_pipeline/README.md),
[nlp](nlp/README.md), [optimization](optimization/README.md), [simulation](simulation/README.md),
[reports](reports/README.md), [tests](tests/README.md). The full methodology is in the
[proposal](docs/project_proposal.pdf); progress, schedule and deviations from the proposal are in
[plan.md](plan.md). A web interface is planned only if time allows.

## Data and models

| Source | Use | Reference |
|---|---|---|
| Yahoo Finance | Daily adjusted prices of 9 sector ETFs, TLT, GLD, SPY | via `yfinance` |
| FRED | 3-month T-bill rate (`DTB3`) | public CSV export |
| Federal Reserve | FOMC statements and minutes | [federalreserve.gov](https://www.federalreserve.gov/monetarypolicy.htm) |
| Stance model | Hawkish / dovish / neutral / irrelevant | [Shah et al. (2025)](https://huggingface.co/gtfintechlab/model_federal_reserve_system_stance_label), CC BY-NC-SA 4.0 |
| FinBERT | Positive / negative / neutral | [Araci (2019)](https://huggingface.co/ProsusAI/finbert) |

Downloaded data and models are not stored in the repository.
