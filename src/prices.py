"""Daily price data via yfinance (price API)."""
import pandas as pd
import yfinance as yf


def daily_prices(tickers: list[str], start: str, end: str | None = None) -> pd.DataFrame:
    """Long table: date, ticker, adj_close (split+dividend adjusted), raw_close (as traded), volume.

    raw_close is rebuilt from split events so market cap = shares outstanding (as reported then) x raw_close.
    """
    df = yf.download(
        tickers, start=start, end=end, auto_adjust=False, actions=True,
        group_by="ticker", progress=False, threads=True,
    )
    long = df.stack(level=0, future_stack=True).rename_axis(["date", "ticker"]).reset_index()
    long = long.rename(columns={"Adj Close": "adj_close", "Close": "close", "Volume": "volume",
                                "Stock Splits": "split"})
    long = long.dropna(subset=["adj_close"]).sort_values(["ticker", "date"])

    # Yahoo's Close is split-adjusted. Undo splits: multiply by the product of all splits AFTER each date.
    long["split"] = long["split"].fillna(0).replace(0, 1.0)
    rev_cum = long.groupby("ticker")["split"].transform(lambda s: s[::-1].cumprod()[::-1])
    long["raw_close"] = long["close"] * (rev_cum / long["split"])
    return long[["date", "ticker", "adj_close", "raw_close", "volume"]].reset_index(drop=True)
