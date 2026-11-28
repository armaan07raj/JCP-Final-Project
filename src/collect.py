"""Run all scrapers and save raw data to data/raw/.

    python -m src.collect            # everything (resumable: skips companies already scraped)
    python -m src.collect --limit 50 # quick test on 50 companies
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from src.config import BENCHMARK, PRICE_START, RAW_DIR
from src.news import recent_news
from src.prices import daily_prices
from src.sec import company_facts, parse_filings
from src.universe import scrape_sp500

SEC_DIR = RAW_DIR / "sec"


def collect_universe() -> pd.DataFrame:
    df = scrape_sp500()
    df.to_csv(RAW_DIR / "sp500_constituents.csv", index=False)
    print(f"universe: {len(df)} tickers")
    return df


def _one_company(cik: str) -> tuple[str, int]:
    path = SEC_DIR / f"{cik}.parquet"
    if path.exists():
        return cik, -1
    facts = company_facts(cik)
    df = parse_filings(facts) if facts else pd.DataFrame()
    df.to_parquet(path, index=False)  # empty file marks "done, nothing usable"
    return cik, len(df)


def collect_sec(ciks: list[str], workers: int = 6) -> pd.DataFrame:
    SEC_DIR.mkdir(parents=True, exist_ok=True)
    done = 0
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(_one_company, c) for c in ciks]
        for fut in as_completed(futures):
            try:
                fut.result()
            except Exception as exc:  # keep going; one bad company shouldn't kill the run
                print("  SEC error:", exc)
            done += 1
            if done % 50 == 0:
                print(f"  SEC {done}/{len(ciks)}")
    frames = [pd.read_parquet(p) for p in SEC_DIR.glob("*.parquet")]
    filings = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    filings.to_parquet(RAW_DIR / "sec_filings.parquet", index=False)
    print(f"SEC filings: {len(filings)} rows from {filings['cik'].nunique()} companies")
    return filings


def collect_prices(tickers: list[str]) -> pd.DataFrame:
    prices = daily_prices(sorted(set(tickers) | {BENCHMARK}), start=PRICE_START)
    prices.to_parquet(RAW_DIR / "prices.parquet", index=False)
    print(f"prices: {len(prices)} rows, {prices['ticker'].nunique()} tickers")
    return prices


def collect_news(tickers: list[str]) -> pd.DataFrame:
    frames = []
    with ThreadPoolExecutor(8) as pool:
        for df in pool.map(recent_news, tickers):
            frames.append(df)
    news = pd.concat(frames, ignore_index=True)
    news.to_csv(RAW_DIR / "news_headlines.csv", index=False)
    print(f"news: {len(news)} headlines")
    return news


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--skip-news", action="store_true")
    args = ap.parse_args()

    uni = collect_universe()
    if args.limit:
        uni = uni.head(args.limit)
    collect_sec(uni["cik"].unique().tolist())
    collect_prices(uni["yf_ticker"].tolist())
    if not args.skip_news:
        collect_news(uni["yf_ticker"].tolist())


if __name__ == "__main__":
    main()
