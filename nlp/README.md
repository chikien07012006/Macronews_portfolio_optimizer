# nlp

The news path: FOMC text to weekly news features. Method and results are in the
[main README](../README.md#how-it-works).

- [preprocess.py](preprocess.py): cleans the stored statements and minutes and splits them
  into sentences (`python -m nlp.preprocess --show 5`).
- [score.py](score.py): scores every document with two pre-trained models, stance and
  sentiment, and stores the result in `doc_scores` (`python -m nlp.score`).
- [news_features.py](news_features.py): turns the document scores into three z-scored numbers
  per decision week (`python -m nlp.news_features`).

Documents are assigned to decision weeks with `common.calendar.assign_week`: anything
published after 16:00 ET on a decision date belongs to the next week.

Dependencies (PyTorch, Transformers) are in [requirements-nlp.txt](../requirements-nlp.txt)
and are only needed for scoring. The models (about 1.9 GB) are downloaded on first use; all
documents take about 6 minutes on an M1 Pro.
