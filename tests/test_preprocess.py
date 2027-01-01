import pandas as pd
import pytest

from data_pipeline.database import connect, upsert
from nlp.preprocess import document_sentences, load_sentences, split_sentences

STATEMENT = """June 15, 2022
Federal Reserve issues FOMC statement
For release at 2:00 p.m. EDT
Share
Job gains have been robust in recent months. Inflation remains elevated across many categories.
The Committee decided to raise the target range to 1-1/2 to 1-3/4 percent.
Voting for the monetary policy action were Jerome H. Powell, Chair; John C. Williams, Vice Chair.
Implementation Note issued June 15, 2022"""

MINUTES = """Minutes of the Federal Open Market Committee
PRESENT:
Jerome H. Powell, Chair
Lorie K. Logan, Manager, System Open Market Account
Review of Monetary Policy Strategy, Tools, and Communication Practices
Participants discussed a special topic at some length today.
Developments in Financial Markets and Open Market Operations
The manager turned first to a discussion of financial market developments.
The Committee voted to extend a swap arrangement with a foreign central bank.
By unanimous vote, the Committee ratified these transactions.
Participants' Views on Current Conditions and the Economic Outlook
Participants agreed that inflation pressures had increased. Some saw risks to growth ahead.
At the conclusion of the discussion, the Committee voted to authorize and direct the Federal Reserve Bank of New York to act.
"Information received since the last meeting indicates that growth is solid."
Voting for this action: Jerome H. Powell and John C. Williams."""


@pytest.mark.parametrize("text, expected", [
    ("Growth slowed. Inflation rose.", ["Growth slowed.", "Inflation rose."]),
    ("Prices rose 2.5 percent in May. Wages fell.", ["Prices rose 2.5 percent in May.", "Wages fell."]),
    ("Yields on U.S. Treasury securities rose.", ["Yields on U.S. Treasury securities rose."]),
    ("Exports rose in the U.S. The dollar fell.", ["Exports rose in the U.S.", "The dollar fell."]),
    ("Mr. Lacker and Jerome H. Powell agreed.", ["Mr. Lacker and Jerome H. Powell agreed."]),
    ('They saw "further firming." Others did not.', ['They saw "further firming."', "Others did not."]),
    ("Growth slowed (see chart). In 2008 it fell.", ["Growth slowed (see chart).", "In 2008 it fell."]),
    ("", []),
])
def test_split_sentences(text, expected):
    assert split_sentences(text) == expected


def test_statement_keeps_only_policy_text():
    assert document_sentences(STATEMENT, "statement") == [
        "Job gains have been robust in recent months.",
        "Inflation remains elevated across many categories.",
        "The Committee decided to raise the target range to 1-1/2 to 1-3/4 percent.",
    ]


def test_minutes_keep_only_the_regular_agenda():
    assert document_sentences(MINUTES, "minutes") == [
        "The manager turned first to a discussion of financial market developments.",
        "The Committee voted to extend a swap arrangement with a foreign central bank.",
        "Participants agreed that inflation pressures had increased.",
        "Some saw risks to growth ahead.",
    ]


def test_old_minutes_without_headings():
    text = MINUTES.replace("Developments in Financial Markets and Open Market Operations\n", "").replace(
        "The manager turned first", "The Manager of the System Open Market Account turned")
    assert document_sentences(text, "minutes")[0].startswith("The Manager of the System")


@pytest.mark.parametrize("missing", ["Developments in Financial Markets", "At the conclusion"])
def test_minutes_without_markers_raise(missing):
    lines = [x for x in MINUTES.split("\n") if not x.startswith((missing, "Voting for", "The manager"))]
    with pytest.raises(ValueError):
        document_sentences("\n".join(lines), "minutes")


def test_short_fragments_and_headings_are_dropped():
    text = "Share\nA heading without a final full stop\nSee below.\nThe Committee will act as needed."
    assert document_sentences(text, "statement") == ["The Committee will act as needed."]


def test_paragraph_broken_by_the_page_is_rejoined():
    text = "Growth slowed in the spring. The implied\npath of the policy rate shifted down."
    assert document_sentences(text, "statement") == [
        "Growth slowed in the spring.", "The implied path of the policy rate shifted down."]


def test_long_paragraph_without_full_stop_is_kept():
    text = ("Bank credit was flat in April and May. " + "Loans declined further in most categories " * 3).strip()
    assert document_sentences(text, "statement")[0] == "Bank credit was flat in April and May."


def test_unknown_type_raises():
    with pytest.raises(ValueError):
        document_sentences("text", "speech")


def test_load_sentences(tmp_path):
    conn = connect(tmp_path / "t.db")
    with pytest.raises(ValueError, match="download_fomc"):
        load_sentences(conn)
    upsert(conn, "documents", pd.DataFrame({
        "doc_id": ["statement_20220615"], "doc_type": ["statement"],
        "meeting_date": pd.to_datetime(["2022-06-15"]),
        "released_at": pd.to_datetime(["2022-06-15 14:00"]).tz_localize("America/New_York"),
        "url": ["u"], "text": [STATEMENT]}))
    out = load_sentences(conn)
    assert out["position"].tolist() == [1, 2, 3]
    assert out["released_at"].iloc[0] == pd.Timestamp("2022-06-15 14:00", tz="America/New_York")
