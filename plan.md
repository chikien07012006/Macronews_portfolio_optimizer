# Implementation Plan

MacroNews Portfolio Lab · last updated 2027-01-02

This document describes how the system in [docs/project_proposal.pdf](docs/project_proposal.pdf)
is being built: the milestones, their order, the schedule, and where the implementation
deliberately differs from the proposal.

## Deadlines

| Milestone | Date |
|---|---|
| Progress report | 13 Nov 2026 |
| Final presentation | 08 Jan 2027 |
| Final report | 15 Jan 2027 |

## Design principles

1. **Prepare once, replay week by week.** All data are downloaded and all documents scored
   ahead of time. The simulator then steps through history and, at each decision date,
   only reads data that were available at that moment (prices up to the close, documents up
   to 16:00 ET). This point-in-time access is the single place where time is enforced.
2. **Price path first.** Prices → technical views → Black–Litterman → QP → replay gives a
   complete, working system without any NLP. It is the target for the progress report.
3. **Views are source-agnostic.** The view generator takes any feature matrix, so news
   features plug into the same code as technical features.
4. **No look-ahead is an invariant**, covered by unit tests in every milestone that handles
   time.
5. **The 2018–2023 test period is used once**, for the final results. All tuning happens on
   2013–2017.
6. **Keep the stack small.** Plain Python packages run from the repository root, one SQLite
   file for storage, one YAML file for configuration.

## Architecture

| Folder | Responsibility | Milestones |
|---|---|---|
| `common/` | Config loader, weekly decision and execution calendar | C0 |
| `data_pipeline/` | Downloading, cleaning and storing all data in SQLite | C0, C1, C5 |
| `optimization/` | Ledoit–Wolf covariance, equilibrium prior, Black–Litterman, QP, baselines | C2 |
| `simulation/` | Point-in-time replay, features and Ridge views, rebalancing, metrics | C3, C4, C7, C8 |
| `nlp/` | Sentence splitting, document scoring with pre-trained models, weekly news features | C5–C7 |
| `backend/` | FastAPI: run, list and compare simulations, weekly drill-down | C9 |
| `frontend/` | React interface for configuring and comparing runs | C9 |

Deployment (C9) uses Docker Compose with a backend and a frontend service. The SQLite file
is mounted into the backend container as a volume, so no database server is needed.

## Milestones

### C0: Foundation — done
- `config.yaml` with all parameters from the proposal; typed loader with overrides.
- Weekly calendar: decision date = last trading day of the week; execution at the next
  close; documents assigned to weeks by the 16:00 ET cut-off (DST-aware).
- SQLite storage: schema, upsert and query helpers.
- Unit tests, including a randomized no-look-ahead test for document assignment.

### C1: Market data — done
- Daily adjusted prices from Yahoo Finance for the 11 core assets, XLRE, XLC and SPY,
  2009–2023.
- DTB3 and selected macro series from FRED; daily risk-free rate.
- Daily and weekly excess returns.
- Data validation: missing days, stale prices, outlier returns, coverage report.

### C2: Optimization engine — done
- Ledoit–Wolf covariance on 252 days, scaled to the 4-week horizon.
- Equilibrium prior π = δΣw_ref (w_ref: 70% sectors equally weighted, 20% TLT, 10% GLD).
- Black–Litterman posterior in Woodbury form.
- Long-only mean-variance QP with turnover penalty (CVXPY with Clarabel; if the solver fails, current weights are kept).
- Closed-form Lagrange solution and KKT checks as solver tests.
- Baselines: equal weight, minimum variance, inverse volatility, Markowitz, BL without views.
- Tested on synthetic data, independent of C1.

### C3: Technical features and view generator — done
- MOM (12 weeks, skipping the latest), REV (latest week), VOL (20 days), cross-sectionally
  standardized.
- Ridge view generator for any feature source: purged expanding window (minimum 156
  weeks), view only if |q| > 0.5σ, Ω from out-of-fold residuals; builds P, q, Ω.

### C4: Replay engine and metrics — done
- Point-in-time data access per decision date.
- Weekly walk-forward loop: drifted weights, execution at the next close, transaction costs.
- Metrics: annualized return and volatility, Sharpe, Sortino, maximum drawdown, CVaR 95%,
  turnover. Runs saved with their configuration.
- **Result: a technical-only simulation running end to end (progress report).**

### C5–C8: News views from FOMC text — done (sprint of 1–2 January)

**Question:** do views built from Federal Reserve text improve the portfolio beyond what
technical views already give? The key comparison is *technical + news* against *technical only*.

```
FOMC text → sentences → hawkish/dovish and sentiment scores → 3 numbers per document
→ 3 numbers per week → z-scores → one Ridge per ETF → news views (P, q, Ω)
→ Black–Litterman, stacked with the technical views → QP → backtest
```

**Roles.** Kiên: ideas and decisions, understanding each step, running every command, checking
the results. Claude: writes the code and tests, one step at a time. A step starts only when
the check of the previous step has passed.

The commands below are the planned interface; each one exists once its step is coded.

#### Day 1 (Fri 1 Jan): from text to scores

**Step 1. Download the documents** · `data_pipeline/download_fomc.py`
- FOMC statements and minutes, 2006–2023, from federalreserve.gov: about 290 documents.
  Starting in 2006 leaves 156 weeks for z-scores plus 156 weeks of Ridge training before 2013.
- New table `documents`: id, type, meeting date, **release time (ET)**, text.
- Skip press releases that are not policy decisions (e.g. swap lines, 9 May 2010).
- Run: `python -m data_pipeline.download_fomc`
- Check: 8 scheduled meetings per year; minutes carry their release date (about 3 weeks
  after the meeting), not the meeting date.
- Understand: why would using the meeting date of the minutes be look-ahead?

**Step 2. Clean and split into sentences** · `nlp/preprocess.py`
- Remove menus, attendance lists, voting records and very short fragments.
- Run: `python -m nlp.preprocess --show 5`
- Check: read 5 documents by hand.

**Step 3. Score every document** (replaces the former steps 3 and 4) · `nlp/score.py`
- Two public pre-trained models, nothing trained by us: the Federal Reserve stance model of
  Shah et al. (2025), `gtfintechlab/model_federal_reserve_system_stance_label`, and
  `ProsusAI/finbert` for sentiment. FOMC-RoBERTa (2023) needs manual approval by its authors.

| Score | Definition | Meaning |
|---|---|---|
| STANCE | (hawkish − dovish) / (hawkish + dovish + neutral) sentences, in [−1, 1]; irrelevant sentences are not counted | Is the Fed leaning towards tightening? |
| ΔSTANCE | STANCE − STANCE of the previous document of the same type | Has the Fed changed its tone? |
| SENT | mean over sentences of P(positive) − P(negative) | Does the Fed describe the economy as good or bad? |

- Stored in the table `doc_scores`. Only new or changed documents are scored again.
- Run: `python -m nlp.score`, then `python -m nlp.score --show statement_20220615` to read the
  label of every sentence.
- Check: STANCE is higher in 2022 (rapid hikes) than in 2020 (cuts to near zero).
- Understand: why may all documents be scored once, before the backtest?

#### Day 2 (Sat 2 Jan): from scores to portfolio

**Step 5. Weekly features** · `nlp/news_features.py`
- Assign each document to a week by release time (16:00 ET cut-off, existing `assign_week`).
- Weekly value = weighted mean of documents from the last 8 weeks, weight 0.5^(age in days / 14).
- z = (value − mean of the previous 156 weeks) / their standard deviation.
- Every ETF gets the same 3 numbers; its own Ridge learns its own reaction.
- Run: `python -m nlp.news_features`, then `python -m nlp.news_features --week 2022-06-17` to see
  how the numbers of one week arise. Tests: `pytest tests/test_news_features.py`
- Check: adding a future document leaves all earlier features unchanged.

**Step 6. News views in Black–Litterman** · `simulation/strategies.py`
- Ridge per ETF: q = a + b₁·STANCE + b₂·ΔSTANCE + b₃·SENT, the excess return over the next
  4 weeks. Same `generate_views` as the technical views: view only if |q| > 0.5σ, Ω = c·σ².
- Combined strategy: stack P and q by rows, Ω block-diagonal. `posterior` does not change.
- Run on 2013–2017 first:
  `python -m simulation.experiment --start 2013-01-01 --end 2017-12-31 --out reports/validation`
- Check: count the news views per year. With almost none, the news strategy equals "no views"
  and says nothing about news; adjust the threshold on 2013–2017 only.
- Result on 2013–2017: Sharpe 1.35 without views, 1.32 technical, 1.23 news, 1.23 both. There are
  152 news views, all positive. About 70% of a typical view is the ETF's own average return (the
  Ridge intercept), not news, and the news part did not predict returns (correlation −0.06).

**Step 7. Evaluate** · `simulation/experiment.py`, `simulation/report.py`
- Fix all settings, then run 2018–2023 once.

  | Strategy | Shows |
  |---|---|
  | BL, no views | starting point |
  | BL + technical | value of price signals |
  | BL + news | value of Fed text alone |
  | BL + technical + news | **value of Fed text beyond prices** |

- Report return, volatility, Sharpe, maximum drawdown and turnover, 2013–2017 and 2018–2023
  separately, with a stationary bootstrap for the Sharpe difference (block length 8 weeks,
  5,000 resamples).
- Ablations, fixed before the test period was run: sources, leave one news feature out, past
  average return removed from the views, placebo with time-shifted news.
- Run: `python -m simulation.experiment`, `python -m simulation.ablation`, `python -m simulation.report`.
- No improvement is also a valid result and is reported as such. **Result: see
  [README.md](README.md#findings).**

**Cut first if time runs out:** SENT, then the bootstrap.
**Not in this sprint:** FNSPID and sector news, topic labels, press conferences, uncertainty
index, sensitivity analysis. They are presented as future work.

### C9: Web simulator
- FastAPI: `POST /backtest`, `GET /runs`, `GET /compare`, `GET /week/{date}`.
- React interface: configuration, equity and drawdown charts, weights over time,
  run comparison, weekly drill-down.
- Docker Compose.

### C10: Reports
- Progress report, final presentation, final report.

## Schedule

| Dates | Work |
|---|---|
| 30 Oct – 17 Nov | C0–C4: done |
| Fri 1 Jan | Steps 1–3: documents, sentences, scores |
| Sat 2 Jan | Steps 5–7: features, news views, evaluation |
| 3 – 7 Jan | Slides and rehearsal |
| 8 Jan | Final presentation |
| 9 – 15 Jan | Final report; C9 only if time allows |

## Deviations from the proposal

| Proposal | Implementation | Reason |
|---|---|---|
| MySQL database | SQLite (single file, Python standard library) | The simulator is read-mostly and single-user; no server to run or deploy. |
| FOMC text and FNSPID financial news | FOMC statements and minutes only | Time. Conclusions are about Fed communication, not news in general. |
| Own topic labels; multi-task FinBERT (topic, sentiment, stance) | Pre-trained models only: Fed stance model (Shah et al., 2025) and FinBERT for sentiment | No time for annotation or training. |
| Topic, sector and uncertainty indices | STANCE, ΔSTANCE, SENT | Follows from using FOMC text only. |

## Open decisions

- [ ] Is the web simulator (C9) required for the course?
- [ ] Ridge `alpha` (fixed at 1.0) and the turnover penalty are not tuned yet; use 2013–2017 only.

## Known limitations

- **The test period has been seen.** The November run covered 2013–2023, so 2018–2023 is not an
  untouched holdout for the technical strategies. This must be stated in the report.
- **Text model and time.** The stance model was trained on Fed minutes from 1996–2024, which
  includes the backtest years. It learned how to read a sentence, not how prices moved, so the
  effect is probably small, but it is look-ahead and was not measured.
- **Domain shift.** Pre-trained FinBERT learned sentiment from financial news and reports, not
  from Fed documents. The stance model learned from minutes only, not from statements.
- **Few events.** There are about 16 documents a year, so the news signal changes slowly and
  the evidence is limited.
- **Independent view errors.** The block-diagonal Ω assumes news and technical view errors
  are uncorrelated, as stated in the proposal.
