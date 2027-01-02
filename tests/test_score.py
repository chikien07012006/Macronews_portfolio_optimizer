import pandas as pd
import pytest

from data_pipeline.database import connect, query, upsert
from nlp import score
from nlp.score import SENTIMENT, STANCE, load_scores, score_document, score_documents

HAWKISH = "Inflation remains elevated and further increases will be appropriate."
DOVISH = "The Committee will keep rates low to support the recovery."
NEUTRAL = "The Committee will continue to monitor incoming economic data."
IRRELEVANT = "The next meeting will be held on a Tuesday."
LABEL = {HAWKISH: "hawkish", DOVISH: "dovish", NEUTRAL: "neutral", IRRELEVANT: "irrelevant"}


def one_hot(labels, columns):
    return pd.DataFrame([[float(c == label) for c in columns] for label in labels], columns=list(columns))


def fake_load(model):
    """Stands in for the real models: knows the four sentences above."""
    if model is STANCE:
        return lambda texts: one_hot([LABEL[t] for t in texts], STANCE.labels)
    return lambda texts: one_hot(["negative" if t == HAWKISH else "neutral" for t in texts], SENTIMENT.labels)


def document(doc_id, doc_type, released, sentences):
    text = "\n".join(sentences)
    if doc_type == "minutes":
        text = f"Developments in Financial Markets\n{text}\nThe vote encompassed approval of the text."
    return {"doc_id": doc_id, "doc_type": doc_type, "meeting_date": released[:10],
            "released_at": released, "url": "u", "text": text}


@pytest.fixture
def conn(tmp_path):
    connection = connect(tmp_path / "t.db")
    upsert(connection, "documents", pd.DataFrame([
        document("statement_a", "statement", "2020-01-29T19:00:00Z", [DOVISH, DOVISH, NEUTRAL, NEUTRAL]),
        document("minutes_a", "minutes", "2020-02-19T19:00:00Z", [DOVISH, NEUTRAL]),
        document("statement_b", "statement", "2020-03-18T18:00:00Z", [HAWKISH, NEUTRAL]),
    ]))
    yield connection
    connection.close()


def test_stance_ignores_irrelevant_sentences():
    labels = ["hawkish"] * 5 + ["dovish"] * 2 + ["neutral"] * 3 + ["irrelevant"] * 10
    sentiment = pd.DataFrame({"positive": [0.5] * 20, "negative": [0.25] * 20, "neutral": [0.25] * 20})
    result = score_document(one_hot(labels, STANCE.labels), sentiment)
    assert (result["hawkish"], result["dovish"], result["neutral"], result["irrelevant"]) == (5, 2, 3, 10)
    assert result["stance"] == pytest.approx(0.3)
    assert result["sent"] == pytest.approx(0.25)


def test_document_without_relevant_sentences_has_no_lean():
    result = score_document(one_hot(["irrelevant"], STANCE.labels), one_hot(["neutral"], SENTIMENT.labels))
    assert result["stance"] == 0.0


def test_label_order():
    # output order of each model; a mix-up would flip or destroy the signal
    assert STANCE.labels == ("neutral", "hawkish", "dovish", "irrelevant")
    assert SENTIMENT.labels == ("positive", "negative", "neutral")


def test_scores_are_stored_with_change_from_same_type(conn):
    assert score_documents(conn, fake_load) == 3
    scores = load_scores(conn).set_index("doc_id")
    assert list(scores.index) == ["statement_a", "minutes_a", "statement_b"]
    assert scores["stance"].tolist() == [-0.5, -0.5, 0.5]
    assert scores.loc["statement_b", "d_stance"] == pytest.approx(1.0)     # not against minutes_a
    assert scores["d_stance"].isna().tolist() == [True, True, False]
    assert scores.loc["statement_b", "sent"] == pytest.approx(-0.5)
    assert str(scores["released_at"].dt.tz) == "America/New_York"


def test_only_new_or_changed_documents_are_scored_again(conn, monkeypatch):
    score_documents(conn, fake_load)

    def must_not_load(model):
        raise AssertionError("models loaded although nothing changed")
    assert score_documents(conn, must_not_load) == 0

    upsert(conn, "documents", pd.DataFrame([
        document("statement_b", "statement", "2020-03-18T18:00:00Z", [DOVISH, NEUTRAL])]))
    assert score_documents(conn, fake_load) == 1
    assert load_scores(conn).set_index("doc_id").loc["statement_b", "stance"] == -0.5

    monkeypatch.setattr(score, "MODELS", "another model")
    assert score_documents(conn, fake_load) == 3


def test_interrupted_run_keeps_finished_documents(conn):
    def failing_load(model):
        classify = fake_load(model)

        def run(texts):
            if HAWKISH in texts:
                raise RuntimeError("stopped")
            return classify(texts)
        return run
    with pytest.raises(RuntimeError):
        score_documents(conn, failing_load)
    assert len(query(conn, "SELECT * FROM doc_scores")) == 2
    with pytest.raises(ValueError, match="statement_b"):
        load_scores(conn)
    assert score_documents(conn, fake_load) == 1
