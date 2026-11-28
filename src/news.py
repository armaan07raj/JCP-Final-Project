"""Scrape recent Yahoo Finance headlines for a ticker and score them with a simple keyword lexicon.

Yahoo only exposes the most recent ~20 headlines per ticker, so news is used for the live dashboard
view, not as a model feature (there is no history to train on).
"""
import re
from email.utils import parsedate_to_datetime

import pandas as pd
import requests
from bs4 import BeautifulSoup

from src.config import WEB_HEADERS

RSS_URL = "https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US"
PAGE_URL = "https://finance.yahoo.com/quote/{ticker}/news/"

POSITIVE = {
    "beat", "beats", "surge", "surges", "soar", "soars", "jump", "jumps", "rally", "rallies", "gain", "gains",
    "record", "upgrade", "upgraded", "outperform", "strong", "growth", "raises", "raised", "bullish", "buy",
    "profit", "tops", "climb", "climbs", "rise", "rises", "boost", "wins", "higher", "momentum",
}
NEGATIVE = {
    "miss", "misses", "plunge", "plunges", "drop", "drops", "fall", "falls", "slump", "cut", "cuts",
    "downgrade", "downgraded", "underperform", "weak", "loss", "losses", "lawsuit", "probe", "bearish",
    "sell", "decline", "declines", "lower", "warns", "warning", "layoffs", "recall", "risk", "slides", "sell-off",
}
_WORD = re.compile(r"[a-z\-]+")


def headline_sentiment(text: str) -> int:
    words = _WORD.findall(text.lower())
    return sum(w in POSITIVE for w in words) - sum(w in NEGATIVE for w in words)


def scrape_rss(ticker: str) -> pd.DataFrame:
    xml = requests.get(RSS_URL.format(ticker=ticker), headers=WEB_HEADERS, timeout=20).text
    items = BeautifulSoup(xml, "xml").find_all("item")
    rows = [
        {
            "ticker": ticker,
            "published": parsedate_to_datetime(it.pubDate.text) if it.pubDate else None,
            "title": it.title.get_text(strip=True) if it.title else "",
            "link": it.link.get_text(strip=True) if it.link else "",
            "source": "yahoo_rss",
        }
        for it in items
    ]
    return pd.DataFrame(rows)


def scrape_news_page(ticker: str) -> pd.DataFrame:
    """Fallback: headlines from the Yahoo quote news page HTML."""
    html = requests.get(PAGE_URL.format(ticker=ticker), headers=WEB_HEADERS, timeout=20).text
    soup = BeautifulSoup(html, "lxml")
    rows = []
    for h3 in soup.select("h3"):
        title = h3.get_text(strip=True)
        a = h3.find_parent("a")
        if len(title) > 25 and a is not None:
            rows.append({"ticker": ticker, "published": None, "title": title,
                         "link": a.get("href", ""), "source": "yahoo_page"})
    return pd.DataFrame(rows)


def recent_news(ticker: str) -> pd.DataFrame:
    try:
        df = scrape_rss(ticker)
    except Exception:
        df = pd.DataFrame()
    if df.empty:
        try:
            df = scrape_news_page(ticker)
        except Exception:
            return pd.DataFrame(columns=["ticker", "published", "title", "link", "source", "sentiment"])
    df = df.drop_duplicates("title")
    df["sentiment"] = df["title"].map(headline_sentiment)
    return df.reset_index(drop=True)
