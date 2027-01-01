"""Turn stored FOMC documents into clean sentences, the unit that the classifiers score.

    python -m nlp.preprocess --show 5                       # preview 5 documents
    python -m nlp.preprocess --doc minutes_20130130         # every sentence of one document

Only the policy text is kept:

    statement   from the first paragraph to the voting record
    minutes     from "Developments in Financial Markets" to the vote on the policy directive

For minutes this is the part that every meeting has: markets, staff review and outlook,
participants' views, policy discussion. Left out are attendance, yearly organizational
matters, special topics discussed before the regular agenda, the directive, the statement
quoted again after the vote, dissents and conference calls. Scoring the same sections every
time makes the scores of two meetings comparable.
"""
from __future__ import annotations

import argparse
import re
import sqlite3

import pandas as pd

from data_pipeline.database import connect
from data_pipeline.download_fomc import load_documents

MIN_WORDS = 5
MAX_HEADING_CHARS = 110     # a longer line without a final full stop is a paragraph, not a heading

# Statements: the web header ends with the "Share" button
STATEMENT_END = re.compile(r"^(?:Voting (?:for|in favor|against)|Implementation Note|For media inquiries)", re.I)

# Minutes: section heading (from 2009), or the first regular paragraph (before 2009)
MINUTES_HEADING = re.compile(r"^(?:Market Developments|Developments in (?:Financial )?Markets)\b[^.]*$", re.I)
MINUTES_OPENING = re.compile(
    r"^(?:The manager of the System Open Market Account\b|The manager turned first\b"
    r"|The information reviewed at\b)", re.I)
MINUTES_END = re.compile(
    r"^At the conclusion of the discussion\b.*\bvoted\b|\bto authorize and direct the Federal Reserve Bank"
    r"|^The vote encompassed|^Voting for this action", re.I)

ABBREVIATIONS = {
    "mr.", "mrs.", "ms.", "messrs.", "mses.", "dr.", "jr.", "sr.", "st.", "no.", "vs.", "inc.",
    "co.", "corp.", "e.g.", "i.e.", "a.m.", "p.m.", "u.s.", "u.k.", "d.c.", "etc.", "approx.",
}
# "... in the U.S. The ..." ends a sentence; "the U.S. Treasury" does not
STARTERS = {"The", "In", "A", "An", "At", "On", "It", "This", "These", "However", "Participants", "Members"}
BOUNDARY = re.compile(r"[.?!][\"'”’)\]]*\s+(?=[\"'“‘(\[]*[A-Z0-9])")
# the same formality in every meeting: "By unanimous vote, the Committee ratified these transactions."
FORMALITY = re.compile(r"^By unanimous vote, the Committee ratified\b", re.I)
PARAGRAPH_END = re.compile(r"[.?!:;][\"'”’)\]]*$")


def split_sentences(paragraph: str) -> list[str]:
    """Split at . ? ! followed by a capital or digit, except after abbreviations and initials."""
    sentences, start = [], 0
    for match in BOUNDARY.finditer(paragraph):
        before = paragraph[start:match.end()].split()[-1].lstrip("\"'“‘([")
        following = paragraph[match.end():].split()[0].strip("\"'“‘([,")
        word = before.rstrip("\"'”’)]").lower()
        if re.fullmatch(r"[a-z]\.", word):                          # initial: Jerome H. Powell
            continue
        if word in ABBREVIATIONS:
            may_end = word in {"u.s.", "u.k.", "a.m.", "p.m.", "etc.", "d.c."}
            if not (may_end and following in STARTERS):
                continue
        sentences.append(paragraph[start:match.end()].strip())
        start = match.end()
    sentences.append(paragraph[start:].strip())
    return [s for s in sentences if s]


def statement_body(lines: list[str]) -> list[str]:
    if "Share" in lines:
        lines = lines[lines.index("Share") + 1:]
    end = next((i for i, line in enumerate(lines) if STATEMENT_END.search(line)), len(lines))
    return lines[:end]


def minutes_body(lines: list[str]) -> list[str]:
    """Lines of the regular agenda. Raises if its start or end cannot be found."""
    start = next((i for i, line in enumerate(lines) if MINUTES_HEADING.search(line)), None)
    if start is None:
        start = next((i for i, line in enumerate(lines) if MINUTES_OPENING.search(line)), None)
    if start is None:
        raise ValueError("start of the regular agenda not found")
    end = next((i for i in range(start + 1, len(lines)) if MINUTES_END.search(lines[i])), None)
    if end is None:
        raise ValueError("vote on the policy directive not found")
    return lines[start:end]


def join_broken_lines(lines: list[str]) -> list[str]:
    """Rejoin paragraphs that the web page breaks in the middle of a sentence."""
    joined: list[str] = []
    for line in lines:
        if joined and line[:1].islower() and not PARAGRAPH_END.search(joined[-1]):
            joined[-1] += " " + line
        else:
            joined.append(line)
    return joined


def document_sentences(text: str, doc_type: str) -> list[str]:
    """Clean sentences of one document, in reading order."""
    lines = text.split("\n")
    if doc_type == "statement":
        body = statement_body(lines)
    elif doc_type == "minutes":
        body = minutes_body(lines)
    else:
        raise ValueError(f"unknown document type {doc_type!r}")
    paragraphs = [line for line in join_broken_lines(body)
                  if PARAGRAPH_END.search(line) or len(line) > MAX_HEADING_CHARS]
    sentences = [s for p in paragraphs for s in split_sentences(p)]
    return [s for s in sentences if len(s.split()) >= MIN_WORDS and not FORMALITY.search(s)]


def load_sentences(conn: sqlite3.Connection) -> pd.DataFrame:
    """One row per sentence: doc_id, doc_type, meeting_date, released_at, position, sentence."""
    docs = load_documents(conn)
    if docs.empty:
        raise ValueError("no documents stored; run python -m data_pipeline.download_fomc first")
    rows = []
    for doc in docs.itertuples(index=False):
        try:
            sentences = document_sentences(doc.text, doc.doc_type)
        except ValueError as error:
            raise ValueError(f"{doc.doc_id}: {error}") from error
        if not sentences:
            raise ValueError(f"{doc.doc_id}: no sentences left after cleaning")
        rows += [(doc.doc_id, doc.doc_type, doc.meeting_date, doc.released_at, i, s)
                 for i, s in enumerate(sentences, 1)]
    return pd.DataFrame(rows, columns=["doc_id", "doc_type", "meeting_date", "released_at",
                                       "position", "sentence"])


def _print_document(group: pd.DataFrame, limit: int | None) -> None:
    first = group.iloc[0]
    print(f"\n=== {first.doc_id} | released {first.released_at:%Y-%m-%d %H:%M} ET | {len(group)} sentences")
    numbered = [f"{p:>4}. {s}" for p, s in zip(group["position"], group["sentence"])]
    if limit and len(numbered) > 2 * limit:
        hidden = len(numbered) - 2 * limit
        numbered = [*numbered[:limit], f"      ... {hidden} more sentences ...", *numbered[-limit:]]
    print("\n".join(numbered))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Preview the clean sentences of the FOMC documents.")
    parser.add_argument("--show", type=int, default=5, metavar="N",
                        help="preview N documents spread over the years (default 5)")
    parser.add_argument("--doc", help="print every sentence of one document, e.g. minutes_20130130")
    parser.add_argument("--db", default=None, help="SQLite path (default: data/macronews.db)")
    args = parser.parse_args(argv)
    if args.show < 0:
        parser.error("--show must not be negative")

    conn = connect(args.db)
    try:
        sentences = load_sentences(conn)
    finally:
        conn.close()

    ids = list(sentences["doc_id"].unique())
    if args.doc:
        if args.doc not in ids:
            parser.error(f"unknown document {args.doc}")
        _print_document(sentences[sentences["doc_id"] == args.doc], None)
        return

    n = min(args.show, len(ids))
    chosen = [ids[int((k + 0.5) * len(ids) / n)] for k in range(n)]
    for doc_id in chosen:
        _print_document(sentences[sentences["doc_id"] == doc_id], limit=6)

    size = sentences.groupby(["doc_type", "doc_id"]).size()
    print("\nSentences per document")
    print(size.groupby("doc_type").agg(documents="count", min="min", median="median", max="max").to_string())
    print(f"\nTotal: {len(sentences)} sentences from {len(ids)} documents")


if __name__ == "__main__":
    main()
