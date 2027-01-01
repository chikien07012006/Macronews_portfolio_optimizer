# nlp

The news path: FOMC text to weekly news features. Steps and status are in
[plan.md](../plan.md), C5-C8. So far:

- [preprocess.py](preprocess.py): cleans the stored statements and minutes and splits them
  into sentences (`python -m nlp.preprocess --show 5`).

Documents are assigned to decision weeks with `common.calendar.assign_week`: anything
published after 16:00 ET on a decision date belongs to the next week.

Dependencies (PyTorch, Transformers) are in [requirements-nlp.txt](../requirements-nlp.txt)
and are only needed for fine-tuning or scoring, typically on a cloud GPU.
