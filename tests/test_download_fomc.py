import pandas as pd
import pytest

from common.calendar import assign_week
from data_pipeline import download_fomc as fomc
from data_pipeline.database import connect

HISTORICAL = b"""<body>
<div class="panel"><h5>January 29-30 Meeting - 2013</h5>
  <a href="/newsevents/pressreleases/monetary20130130a.htm">Statement</a>
  <a href="/newsevents/pressreleases/monetary20130130b.htm">Statement on Longer-Run Goals</a>
  <p>Minutes (Released February 20, 2013):<br/>
  <a href="/monetarypolicy/fomcminutes20130130.htm">HTML</a>
  <a href="/monetarypolicy/files/fomcminutes20130130.pdf">PDF</a></p></div>
<div class="panel"><h5>May 9 Conference Call - 2013</h5>
  <a href="/newsevents/press/monetary/20100509a.htm">Statement</a></div>
</body>"""

CALENDAR = b"""<body>
<div class="panel"><h4>2022 FOMC Meetings</h4><div class="row fomc-meeting">
  <a href="/newsevents/pressreleases/monetary20220126a.htm">HTML</a>
  <a href="/newsevents/pressreleases/monetary20220126a1.htm">Implementation Note</a>
  <div>Minutes: <a href="/monetarypolicy/fomcminutes20220126.htm">HTML</a>
  (Released February 16, 2022)</div></div></div>
<div class="panel"><h4>2021 FOMC Meetings</h4></div></body>"""

STATEMENT = b"""<body><div id="menu">Menu</div><div id="article"><p>January 30, 2013</p>
<p>For release at 2:00 p.m. EST</p><!-- <span>hidden</span> --><p>Growth <a href="#">paused</a> in
recent months.<sup><a href="#f1">1</a></sup></p><p>Rates stay at 0 to <sup>1</sup>/4 percent.</p></div></body>"""

SWAPS = b"<body><div id='article'><p>May 9, 2010</p><p>For release at 9:15 p.m. EDT</p></div></body>"
MINUTES = b"<body><p>A joint meeting was held on January 29, 2013.</p></body>"


@pytest.fixture
def fake_fed(monkeypatch):
    pages = {
        "fomchistorical2013.htm": HISTORICAL,
        "monetary20130130a.htm": STATEMENT,
        "fomcminutes20130130.htm": MINUTES,
        "20100509a.htm": SWAPS,
        "fomccalendars.htm": CALENDAR,
    }
    calls = []

    def fetch(url):
        calls.append(url)
        return pages.get(url.rsplit("/", 1)[1])

    monkeypatch.setattr(fomc, "fetch", fetch)
    return calls


def test_historical_page_keeps_only_statement_and_minutes(fake_fed):
    links = fomc.list_documents(2013)
    assert [(x.doc_type, x.url.rsplit("/", 1)[1]) for x in links] == [
        ("statement", "monetary20130130a.htm"),
        ("minutes", "fomcminutes20130130.htm"),
        ("statement", "20100509a.htm"),
    ]
    assert links[1].released == pd.Timestamp("2013-02-20")


def test_recent_years_come_from_the_calendar_page(fake_fed):
    links = fomc.list_documents(2022)
    assert [x.doc_type for x in links] == ["statement", "minutes"]
    assert links[1].released == pd.Timestamp("2022-02-16")


def test_year_without_documents_raises(fake_fed):
    with pytest.raises(ValueError):
        fomc.list_documents(2021)


def test_minutes_without_release_date_raise():
    html = HISTORICAL.replace(b"(Released February 20, 2013)", b"")
    with pytest.raises(ValueError, match="release date"):
        fomc.parse_historical(html)


def test_extract_text_keeps_sentences_whole():
    lines = fomc.extract_text(STATEMENT).split("\n")
    assert "Growth paused in recent months." in lines        # no break at the link, no footnote
    assert "Rates stay at 0 to 1/4 percent." in lines        # fraction kept
    assert "Menu" not in lines
    assert not any("hidden" in line for line in lines)       # HTML comments are not text


@pytest.mark.parametrize("href, is_minutes", [
    ("/fomc/minutes/20060131.htm", True),
    ("/monetarypolicy/fomcminutes20130130.htm", True),
    ("/monetarypolicy/fomc20080625.htm", True),              # one page with an unusual name
    ("/fomc/minutes/20070918.htm#august10", False),          # conference call inside other minutes
    ("/monetarypolicy/fomcpresconf20130320.htm", False),
])
def test_minutes_links(href, is_minutes):
    assert bool(fomc.MINUTES_HREF.search(href)) == is_minutes


@pytest.mark.parametrize("line, expected", [
    ("For release at 2:00 p.m. EST", "2013-01-30 14:00"),
    ("For release at 12:30 p.m. EST", "2013-01-30 12:30"),
    ("For release at 10:00 a.m. EST", "2013-01-30 10:00"),
    ("For immediate release", "2013-01-30 14:15"),
])
def test_statement_release_time(line, expected):
    got = fomc.statement_release(f"January 30, 2013\n{line}\nText")
    assert got == pd.Timestamp(expected, tz="America/New_York")


def test_statement_without_date_raises():
    with pytest.raises(ValueError):
        fomc.statement_release("For immediate release")


def test_download_stores_and_resumes(tmp_path, fake_fed):
    db = tmp_path / "t.db"
    table, _ = fomc.download_fomc(range(2013, 2014), db)
    assert table.loc[2013, ["statement", "minutes"]].tolist() == [1, 1]
    assert table.loc[2013, "min_delay"] == 21

    docs = fomc.load_documents(connect(db)).set_index("doc_id")
    assert set(docs.index) == {"statement_20130130", "minutes_20130130"}    # swap lines skipped
    assert docs.loc["minutes_20130130", "released_at"] == pd.Timestamp(
        "2013-02-20 14:00", tz="America/New_York")

    fake_fed.clear()
    fomc.download_fomc(range(2013, 2014), db)
    assert not any("20130130" in url for url in fake_fed)     # stored documents are not fetched again


def test_minutes_are_not_visible_before_their_release(tmp_path, fake_fed):
    fomc.download_fomc(range(2013, 2014), tmp_path / "t.db")
    docs = fomc.load_documents(connect(tmp_path / "t.db")).set_index("doc_id")
    fridays = pd.DatetimeIndex(pd.date_range("2013-01-25", "2013-03-01", freq="W-FRI"))
    week = assign_week(docs["released_at"], fridays)
    assert week["statement_20130130"] == pd.Timestamp("2013-02-01")
    assert week["minutes_20130130"] == pd.Timestamp("2013-02-22")


def test_find_problems():
    docs = pd.DataFrame({
        "doc_id": ["minutes_20130130"], "doc_type": ["minutes"],
        "meeting_date": pd.to_datetime(["2013-01-30"]),
        "released_at": pd.to_datetime(["2013-01-30 14:00"]).tz_localize("America/New_York"),
        "text": ["short"],
    })
    text = "\n".join(fomc.find_problems(docs, range(2013, 2014)))
    assert "expected 8 minutes, found 1" in text
    assert "0-0 days after" in text
    assert "too short" in text
