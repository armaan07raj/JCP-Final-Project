"""Scrape the S&P 500 constituent table (ticker, sector, CIK) from Wikipedia."""
import pandas as pd
import requests
from bs4 import BeautifulSoup

from src.config import WEB_HEADERS

WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


def scrape_sp500() -> pd.DataFrame:
    """One row per S&P 500 ticker: ticker, name, sector, sub_industry, cik, date_added."""
    html = requests.get(WIKI_URL, headers=WEB_HEADERS, timeout=30).text
    table = BeautifulSoup(html, "lxml").find("table", {"id": "constituents"})

    rows = []
    for tr in table.find_all("tr")[1:]:
        cells = [td.get_text(strip=True) for td in tr.find_all("td")]
        if len(cells) < 7:
            continue
        rows.append(
            {
                "ticker": cells[0],
                "name": cells[1],
                "sector": cells[2],
                "sub_industry": cells[3],
                "date_added": cells[5],
                "cik": cells[6].zfill(10),
            }
        )
    df = pd.DataFrame(rows)
    # Yahoo uses '-' for share classes (BRK.B -> BRK-B)
    df["yf_ticker"] = df["ticker"].str.replace(".", "-", regex=False)
    return df
