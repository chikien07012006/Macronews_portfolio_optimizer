"""Download FOMC statements and minutes from federalreserve.gov into ``documents``.

    python -m data_pipeline.download_fomc                 # 2006..2023
    python -m data_pipeline.download_fomc --refresh       # download again, replace stored rows

Each year has an index page that lists its meetings, with links to the statement and the
minutes. What matters for the backtest is ``released_at``, the moment the public could
first read a document:

    statement   the date printed on its page (the day the meeting ends)
    minutes     the "Released ..." date on the index page, about three weeks AFTER the meeting

Using the meeting date for the minutes would give the backtest text that nobody had yet.
The text is stored almost raw; cleaning and sentence splitting belong to nlp/preprocess.py.
"""
from __future__ import annotations

import argparse
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup, Comment, Tag

from common.config import load_config
from data_pipeline.database import connect, query, upsert

BASE_URL = "https://www.federalreserve.gov"
HISTORICAL_URL = BASE_URL + "/monetarypolicy/fomchistorical{year}.htm"
CALENDAR_URL = BASE_URL + "/monetarypolicy/fomccalendars.htm"  # the most recent years
FIRST_YEAR = 2006       # 156 weeks for z-scores + 156 weeks of Ridge training before 2013
TIMEZONE = "America/New_York"

# Times used when the page prints none. All are before the 16:00 cut-off, so the exact
# minute does not change the week a document is assigned to.
STATEMENT_TIME = "14:15"
MINUTES_TIME = "14:00"

# Unscheduled statements about market operations only, not the policy stance.
NOT_POLICY = {
    "2007-08-10",  # liquidity provision
    "2008-03-11",  # securities lending facility and swap lines
    "2010-05-09",  # swap lines
    "2019-10-11",  # Treasury bill purchases to maintain reserves
}

STATEMENT_HREF = re.compile(r"(?:/press/monetary/|/pressreleases/monetary)\d{8}[a-z]\.htm$")
# the June 2008 minutes are at fomc20080625.htm, without "minutes" in the name
MINUTES_HREF = re.compile(r"/(?:fomc/minutes/|monetarypolicy/fomc(?:minutes)?)(\d{8})\.htm$")
MINUTES_RELEASED = re.compile(r"Minutes.*?Released\s+([A-Za-z]+\.?\s+\d{1,2},\s+\d{4})", re.S)
BLOCK_TAGS = ["p", "div", "br", "li", "tr", "td", "h1", "h2", "h3", "h4", "h5", "h6"]


@dataclass(frozen=True)
class Link:
    doc_type: str                           # statement | minutes
    url: str
    released: pd.Timestamp | None = None    # minutes only; statements print it on the page


def fetch(url: str, retries: int = 3) -> bytes | None:
    """Page content, or None if the page does not exist (404)."""
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, timeout=30)
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            return resp.content
        except requests.RequestException:
            if attempt == retries:
                raise
            time.sleep(2**attempt)
    return None


def _meeting_links(block: Tag) -> list[Link]:
    """Statement and minutes links inside the block of one meeting."""
    links = []
    for a in block.find_all("a", href=True):
        href, label = a["href"].strip(), a.get_text(" ", strip=True)
        # the label excludes other releases, e.g. "Statement on Longer-Run Goals"
        if STATEMENT_HREF.search(href) and label in ("Statement", "HTML"):
            links.append(Link("statement", urljoin(BASE_URL, href)))
        elif MINUTES_HREF.search(href):
            found = MINUTES_RELEASED.search(block.get_text(" ", strip=True))
            if found is None:
                raise ValueError(f"no release date for the minutes {href}")
            links.append(Link("minutes", urljoin(BASE_URL, href), pd.Timestamp(found.group(1))))
    return links


def parse_historical(html: bytes) -> list[Link]:
    """Links of a per-year page (fomchistoricalYYYY.htm): one panel per meeting."""
    panels = BeautifulSoup(html, "lxml").select("div.panel")
    return [link for panel in panels for link in _meeting_links(panel)]


def parse_calendar(html: bytes, year: int) -> list[Link]:
    """Links of one year on the calendar page: one panel per year, one row per meeting."""
    for panel in BeautifulSoup(html, "lxml").select("div.panel"):
        heading = panel.find("h4")
        if heading and heading.get_text(strip=True).startswith(f"{year} FOMC"):
            return [link for row in panel.select("div.fomc-meeting") for link in _meeting_links(row)]
    raise ValueError(f"{year} not found on the calendar page")


def list_documents(year: int) -> list[Link]:
    html = fetch(HISTORICAL_URL.format(year=year))
    if html is not None:
        links = parse_historical(html)
    else:
        calendar = fetch(CALENDAR_URL)
        if calendar is None:
            raise ValueError("the FOMC calendar page was not found")
        links = parse_calendar(calendar, year)
    if not links:
        raise ValueError(f"no documents found for {year}; the page layout may have changed")
    return list(dict.fromkeys(links))


def extract_text(html: bytes) -> str:
    """Main text of a page, one paragraph per line."""
    soup = BeautifulSoup(html, "lxml")
    body = next(filter(None, (soup.find(id=i) for i in ("article", "leftText", "content"))), soup.body)
    if body is None:
        raise ValueError("page has no body")
    for tag in body.find_all(["script", "style", "nav"]):
        tag.decompose()
    for comment in body.find_all(string=lambda s: isinstance(s, Comment)):
        comment.extract()
    for sup in body.find_all("sup"):        # footnote markers; fractions have no link
        if sup.find("a") or sup.find_parent("a"):
            sup.decompose()
    for tag in body.find_all(BLOCK_TAGS):   # line breaks at blocks only, not at inline links
        tag.insert_before("\n")
        tag.insert_after("\n")
    # newlines of the HTML source are ordinary spaces, except the ones just inserted
    for node in body.find_all(string=True):
        if node != "\n":
            node.replace_with(re.sub(r"\s+", " ", node))
    lines = (re.sub(r"\s+", " ", line).strip() for line in body.get_text().split("\n"))
    return "\n".join(line for line in lines if line)


def statement_release(text: str) -> pd.Timestamp:
    """Release moment (ET) printed at the top of a statement page."""
    head = text[:600]
    day = re.search(r"\b[A-Z][a-z]+ \d{1,2}, \d{4}\b", head)
    if day is None:
        raise ValueError("no release date at the top of the statement")
    clock = re.search(r"release at (\d{1,2}):(\d{2}) ([ap])\.?m", head, re.I)
    if clock:
        hour = int(clock[1]) % 12 + (12 if clock[3].lower() == "p" else 0)
        when = f"{hour:02d}:{clock[2]}"
    else:
        when = STATEMENT_TIME
    return pd.Timestamp(f"{pd.Timestamp(day[0]).date()} {when}", tz=TIMEZONE)


def read_document(link: Link) -> dict | None:
    """One row of ``documents``, or None for a statement that is not about policy."""
    html = fetch(link.url)
    if html is None:
        raise ValueError(f"page not found: {link.url}")
    text = extract_text(html)
    if link.doc_type == "statement":
        released = statement_release(text)
        meeting = released.tz_localize(None).normalize()
        if str(meeting.date()) in NOT_POLICY:
            return None
    else:
        released = pd.Timestamp(f"{link.released.date()} {MINUTES_TIME}", tz=TIMEZONE)
        meeting = pd.Timestamp(MINUTES_HREF.search(link.url)[1])
    return {
        "doc_id": f"{link.doc_type}_{meeting:%Y%m%d}",
        "doc_type": link.doc_type,
        "meeting_date": meeting,
        "released_at": released,
        "url": link.url,
        "text": text,
    }


def load_documents(conn) -> pd.DataFrame:
    """All stored documents in release order, with ``released_at`` in New York time."""
    docs = query(conn, "SELECT * FROM documents ORDER BY released_at, doc_id",
                 parse_dates=["meeting_date"])
    docs["released_at"] = pd.to_datetime(docs["released_at"], utc=True).dt.tz_convert(TIMEZONE)
    return docs


def summarize(docs: pd.DataFrame) -> pd.DataFrame:
    """Documents per meeting year and the delay between a meeting and its minutes."""
    year = docs["meeting_date"].dt.year.rename("year")
    counts = docs.groupby([year, "doc_type"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=["statement", "minutes"], fill_value=0)
    minutes = docs[docs["doc_type"] == "minutes"]
    released = minutes["released_at"].dt.tz_localize(None).dt.normalize()
    delay = (released - minutes["meeting_date"]).dt.days.groupby(year)
    return counts.assign(min_delay=delay.min(), max_delay=delay.max())


def find_problems(docs: pd.DataFrame, years: range) -> list[str]:
    """Reasons not to trust the stored documents; empty when everything looks right."""
    table = summarize(docs).reindex(years)
    problems = []
    for y, row in table.iterrows():
        if row["minutes"] != 8:
            problems.append(f"{y}: expected 8 minutes, found {row['minutes']:.0f}")
        if not row["statement"] >= 8:
            problems.append(f"{y}: expected at least 8 statements, found {row['statement']:.0f}")
        if not (row["min_delay"] >= 14 and row["max_delay"] <= 35):
            problems.append(f"{y}: minutes released {row['min_delay']:.0f}-{row['max_delay']:.0f} "
                            "days after the meeting, expected 14-35")
    short = docs.loc[docs["text"].str.len() < 400, "doc_id"]
    problems += [f"{doc_id}: text looks too short" for doc_id in short]
    return problems


def download_fomc(years: range, db_path: str | None = None, refresh: bool = False,
                  workers: int = 4) -> tuple[pd.DataFrame, list[str]]:
    """Download the documents of ``years``; returns (summary table, problems)."""
    conn = connect(db_path)
    try:
        known = set() if refresh else set(query(conn, "SELECT url FROM documents")["url"])
        with ThreadPoolExecutor(workers) as pool:
            links = [link for found in pool.map(list_documents, years) for link in found]
            todo = [link for link in links if link.url not in known]
            print(f"  {len(links)} documents listed, {len(todo)} to download")
            skipped = 0
            for i, row in enumerate(pool.map(read_document, todo), 1):
                if row is None:
                    skipped += 1
                else:               # saved one by one: an interrupted run can be resumed
                    upsert(conn, "documents", pd.DataFrame([row]))
                if i % 50 == 0:
                    print(f"  {i}/{len(todo)}")
        if skipped:
            print(f"  {skipped} statements skipped (market operations, not policy)")
        docs = load_documents(conn)
        docs = docs[docs["meeting_date"].dt.year.isin(years)]
        return summarize(docs), find_problems(docs, years)
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Download FOMC statements and minutes into SQLite.")
    parser.add_argument("--start-year", type=int, default=FIRST_YEAR)
    parser.add_argument("--end-year", type=int, default=cfg.periods.end.year)
    parser.add_argument("--refresh", action="store_true", help="download stored documents again")
    parser.add_argument("--db", default=None, help="SQLite path (default: data/macronews.db)")
    args = parser.parse_args(argv)
    if args.start_year > args.end_year:
        parser.error("--start-year must not be after --end-year")

    print(f"Downloading FOMC statements and minutes, {args.start_year}-{args.end_year}")
    table, problems = download_fomc(range(args.start_year, args.end_year + 1), args.db, args.refresh)
    print("\nDocuments per year; delay = days from the meeting to the release of its minutes")
    print(table.to_string())
    print(f"\nTotal: {table['statement'].sum()} statements, {table['minutes'].sum()} minutes")
    if problems:
        raise SystemExit("CHECK FAILED:\n  " + "\n  ".join(problems))
    print("All checks passed.")


if __name__ == "__main__":
    main()
