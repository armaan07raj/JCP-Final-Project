"""Feature lists and custom sklearn transformers shared by the modeling notebook and the dashboard."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

FUNDAMENTAL = [
    "rev_growth", "eps_growth", "ni_change_to_assets", "net_margin", "op_margin", "margin_change",
    "roa", "ocf_to_assets", "accruals", "leverage", "cash_to_assets", "debt_to_assets", "share_change",
    "rev_growth_accel", "eps_up_streak",
]
VALUATION = ["log_mcap", "book_to_market", "earnings_yield", "sales_yield"]
PRICE = ["ret_5d", "mom_1m", "mom_3m", "mom_12_1", "rel_mom_3m", "vol_3m", "dist_52w_high", "log_dollar_vol"]
FILING = ["filing_lag_days", "is_10k", "filed_month"]
CATEGORICAL = ["sector"]

NUMERIC = FUNDAMENTAL + VALUATION + PRICE + FILING
TARGET = "outperform"

LABELS = {
    "rev_growth": "Revenue growth (YoY)",
    "eps_growth": "Earnings per share growth (YoY)",
    "ni_change_to_assets": "Profit change / assets",
    "net_margin": "Profit margin",
    "op_margin": "Operating margin",
    "margin_change": "Profit margin change (YoY)",
    "roa": "Return on assets",
    "ocf_to_assets": "Operating cash flow / assets",
    "accruals": "Accruals",
    "leverage": "Liabilities / assets",
    "cash_to_assets": "Cash / assets",
    "debt_to_assets": "Long-term debt / assets",
    "share_change": "Share count change (YoY)",
    "rev_growth_accel": "Revenue growth acceleration",
    "eps_up_streak": "Quarters of earnings growth in a row",
    "log_mcap": "Company size (log market cap)",
    "book_to_market": "Book value / market cap",
    "earnings_yield": "Earnings / market cap",
    "sales_yield": "Revenue / market cap",
    "ret_5d": "5-day price change before filing",
    "mom_1m": "1-month price change",
    "mom_3m": "3-month price change",
    "mom_12_1": "12-month price change (skip last month)",
    "rel_mom_3m": "3-month price change vs SPY",
    "vol_3m": "3-month volatility",
    "dist_52w_high": "Distance from 52-week high",
    "log_dollar_vol": "Trading volume (log dollars)",
    "filing_lag_days": "Days from quarter end to filing",
    "is_10k": "Annual report (10-K)",
    "filed_month": "Filing month",
}

# Plain-language definition of each feature, shown on the dashboard.
DEFINITIONS = {
    "rev_growth": "Revenue this quarter compared to the same quarter one year earlier.",
    "eps_growth": "Earnings per share this quarter compared to the same quarter one year earlier.",
    "ni_change_to_assets": "Change in profit from one year earlier, divided by total assets.",
    "net_margin": "Profit divided by revenue.",
    "op_margin": "Profit from normal business operations, divided by revenue.",
    "margin_change": "Profit margin this quarter minus profit margin one year earlier.",
    "roa": "Profit divided by total assets.",
    "ocf_to_assets": "Cash that normal business operations bring in, divided by total assets.",
    "accruals": "Return on assets minus operating cash flow / assets. A high value means profit that cash does not support.",
    "leverage": "Total liabilities divided by total assets.",
    "cash_to_assets": "Cash divided by total assets.",
    "debt_to_assets": "Long-term debt divided by total assets.",
    "share_change": "Change in the number of shares from one year earlier. A negative value means the company bought back shares.",
    "rev_growth_accel": "Revenue growth this quarter minus revenue growth last quarter.",
    "eps_up_streak": "Number of quarters in a row that earnings per share grew.",
    "log_mcap": "Market cap on a log scale. Market cap is the share price times the number of shares.",
    "book_to_market": "Book value (assets minus liabilities) divided by market cap.",
    "earnings_yield": "Yearly profit divided by market cap.",
    "sales_yield": "Yearly revenue divided by market cap.",
    "ret_5d": "Price change in the 5 trading days before the filing date.",
    "mom_1m": "Price change in the month before the filing date.",
    "mom_3m": "Price change in the 3 months before the filing date.",
    "mom_12_1": "Price change from 12 months to 1 month before the filing date.",
    "rel_mom_3m": "3-month price change minus SPY's 3-month price change.",
    "vol_3m": "Volatility of daily price changes in the 3 months before the filing date.",
    "dist_52w_high": "How far the price is below its highest price in the last 52 weeks.",
    "log_dollar_vol": "Average daily trading volume in dollars, on a log scale.",
    "filing_lag_days": "Number of days between the end of the quarter and the filing date.",
    "is_10k": "1 if the filing is a 10-K (annual report). 0 if it is a 10-Q (quarterly report).",
    "filed_month": "Month of the filing date.",
    "sector": "Industry group of the company, for example Technology or Energy.",
}


def label(col: str) -> str:
    if col.startswith("sector_"):
        return "Sector: " + col.removeprefix("sector_")
    return LABELS.get(col, col)


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each column to quantiles learned on the training fold (financial ratios have wild tails)."""

    def __init__(self, lower: float = 0.01, upper: float = 0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Columns the model pipeline expects, in order."""
    return df[NUMERIC + CATEGORICAL]
