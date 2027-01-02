"""Score every stored FOMC document with two pre-trained sentence classifiers.

    python -m nlp.score                                     # score new or changed documents
    python -m nlp.score --show minutes_20220615             # label every sentence of one document

Per document, stored in the table ``doc_scores``:

    stance   (hawkish - dovish) / (hawkish + dovish + neutral) sentences, in [-1, 1].
             Sentences labelled irrelevant (not about monetary policy) are not counted.
    sent     mean over all sentences of P(positive) - P(negative), in [-1, 1]

Nothing is trained here. Each score depends only on the text and two fixed models, so it can
be computed once, ahead of the backtest. ``released_at`` decides when a score may be used.
The stance model was trained on minutes from 1996-2024, which includes the backtest years;
this mild look-ahead is listed in plan.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from data_pipeline.database import connect, query, upsert
from data_pipeline.download_fomc import load_documents
from nlp.preprocess import load_sentences

BATCH_SIZE = 16
MAX_TOKENS = 512


@dataclass(frozen=True)
class Model:
    repo: str
    revision: str               # exact version, so that results can be reproduced
    labels: tuple[str, ...]     # in the order of the model's outputs


# Shah et al. (2025). Its config only says LABEL_0..3; the names are from the model card and
# differ in order from the older FOMC-RoBERTa (dovish, hawkish, neutral).
STANCE = Model("gtfintechlab/model_federal_reserve_system_stance_label",
               "7695c0aebcd1a85ee23ff41df6a57b024e20f82b",
               ("neutral", "hawkish", "dovish", "irrelevant"))
SENTIMENT = Model("ProsusAI/finbert", "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031",
                  ("positive", "negative", "neutral"))
MODELS = f"{STANCE.repo}@{STANCE.revision[:8]} {SENTIMENT.repo}@{SENTIMENT.revision[:8]}"

# sentences -> one row per sentence, one probability column per label
Classifier = Callable[[list[str]], pd.DataFrame]


def load_classifier(model: Model) -> Classifier:
    """Load a model (downloaded on first use) onto the GPU if there is one."""
    import torch            # heavy and only needed for scoring, so not imported with the module
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model.repo, revision=model.revision)
    network = AutoModelForSequenceClassification.from_pretrained(
        model.repo, revision=model.revision, dtype=torch.float32).to(device).eval()
    if network.config.num_labels != len(model.labels):
        raise ValueError(f"{model.repo}: expected {len(model.labels)} labels, "
                         f"found {network.config.num_labels}")

    def classify(sentences: list[str]) -> pd.DataFrame:
        probabilities = np.empty((len(sentences), len(model.labels)))
        by_length = sorted(range(len(sentences)), key=lambda i: len(sentences[i]))  # less padding
        with torch.inference_mode():
            for k in range(0, len(sentences), BATCH_SIZE):
                rows = by_length[k:k + BATCH_SIZE]
                batch = tokenizer([sentences[i] for i in rows], padding=True, truncation=True,
                                  max_length=MAX_TOKENS, return_tensors="pt").to(device)
                probabilities[rows] = network(**batch).logits.softmax(dim=-1).cpu().numpy()
        return pd.DataFrame(probabilities, columns=list(model.labels))

    return classify


def score_document(stance: pd.DataFrame, sentiment: pd.DataFrame) -> dict[str, float | int]:
    """Combine the sentence probabilities of one document into its scores."""
    counts = stance.idxmax(axis=1).value_counts().reindex(list(STANCE.labels), fill_value=0)
    relevant = int(counts["hawkish"] + counts["dovish"] + counts["neutral"])
    return {
        **{label: int(counts[label]) for label in ("hawkish", "dovish", "neutral", "irrelevant")},
        "stance": float(counts["hawkish"] - counts["dovish"]) / relevant if relevant else 0.0,
        "sent": float((sentiment["positive"] - sentiment["negative"]).mean()),
    }


def fingerprint(sentences: list[str]) -> str:
    return hashlib.sha256(json.dumps([MODELS, sentences]).encode()).hexdigest()


def score_documents(conn: sqlite3.Connection,
                    load: Callable[[Model], Classifier] = load_classifier) -> int:
    """Score documents that are new, or whose sentences or models changed. Returns how many.

    Each document is saved as soon as it is done, so an interrupted run can be continued.
    """
    sentences = load_sentences(conn).groupby("doc_id", sort=False)["sentence"].agg(list)
    prints = sentences.map(fingerprint)
    stored = query(conn, "SELECT doc_id, fingerprint FROM doc_scores").set_index("doc_id")["fingerprint"]
    todo = sentences[prints != stored.reindex(sentences.index)]
    if todo.empty:
        return 0

    stance, sentiment = load(STANCE), load(SENTIMENT)
    for n, (doc_id, texts) in enumerate(todo.items(), 1):
        scores = score_document(stance(texts), sentiment(texts))
        upsert(conn, "doc_scores", pd.DataFrame([{
            "doc_id": doc_id, **scores, "models": MODELS, "fingerprint": prints[doc_id]}]))
        if n % 20 == 0 or n == len(todo):
            print(f"  scored {n}/{len(todo)} documents", flush=True)
    return len(todo)


def load_scores(conn: sqlite3.Connection) -> pd.DataFrame:
    """Scores of all documents in release order, with ``released_at`` in New York time.

    ``d_stance`` is the change in stance from the previous document of the same type
    (missing for the first one).
    """
    docs = load_documents(conn).drop(columns=["url", "text"])
    scores = query(conn, "SELECT * FROM doc_scores").drop(columns=["models", "fingerprint"])
    out = docs.merge(scores, on="doc_id", how="left", validate="one_to_one")
    missing = out.loc[out["stance"].isna(), "doc_id"]
    if len(missing):
        raise ValueError(f"{len(missing)} documents have no scores (first: {missing.iloc[0]}); "
                         "run python -m nlp.score first")
    out["d_stance"] = out.groupby("doc_type")["stance"].diff()
    return out


def yearly_summary(scores: pd.DataFrame) -> pd.DataFrame:
    """Mean stance per meeting year and document type, and mean sentiment."""
    year = scores["meeting_date"].dt.year.rename("year")
    stance = scores.groupby([year, "doc_type"])["stance"].mean().unstack().add_prefix("stance_")
    return stance.assign(sent=scores.groupby(year)["sent"].mean())


def show_document(conn: sqlite3.Connection, doc_id: str) -> None:
    sentences = load_sentences(conn)
    texts = sentences.loc[sentences["doc_id"] == doc_id, "sentence"].tolist()
    if not texts:
        raise SystemExit(f"unknown document {doc_id}")
    stance, sentiment = load_classifier(STANCE)(texts), load_classifier(SENTIMENT)(texts)
    print("\n   #  stance (probability)   sent  sentence")
    for i, text in enumerate(texts):
        label = stance.iloc[i].idxmax()
        sent = sentiment["positive"].iloc[i] - sentiment["negative"].iloc[i]
        print(f"{i + 1:>4}  {label:<10} {stance.iloc[i].max():>4.2f}       {sent:>+5.2f}  {text}")
    result = score_document(stance, sentiment)
    print("\n" + "  ".join(f"{k}={v:+.3f}" if isinstance(v, float) else f"{k}={v}"
                           for k, v in result.items()))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score the FOMC documents: stance and sentiment.")
    parser.add_argument("--show", metavar="DOC_ID",
                        help="label every sentence of one document without storing anything")
    parser.add_argument("--db", default=None, help="SQLite path (default: data/macronews.db)")
    args = parser.parse_args(argv)

    conn = connect(args.db)
    try:
        if args.show:
            show_document(conn, args.show)
            return
        done = score_documents(conn)
        scores = load_scores(conn)
    finally:
        conn.close()

    print(f"{done} documents scored, {len(scores) - done} already up to date")
    table = yearly_summary(scores)
    print("\nAverage score per meeting year")
    print(table.to_string(float_format=lambda x: f"{x:+.3f}"))
    if {2020, 2022} <= set(table.index):
        for column in ("stance_minutes", "stance_statement"):
            low, high = table.loc[2020, column], table.loc[2022, column]
            print(f"{'OK     ' if high > low else 'PROBLEM'} {column}: "
                  f"2022 (rapid hikes) {high:+.3f}, 2020 (cuts to near zero) {low:+.3f}")


if __name__ == "__main__":
    main()
