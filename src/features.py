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
    "eps_growth": "EPS growth (YoY)",
    "ni_change_to_assets": "Net income change / assets",
    "net_margin": "Net margin",
    "op_margin": "Operating margin",
    "margin_change": "Net margin change (YoY)",
    "roa": "Return on assets",
    "ocf_to_assets": "Operating cash flow / assets",
    "accruals": "Accruals (ROA − OCF/assets)",
    "leverage": "Liabilities / assets",
    "cash_to_assets": "Cash / assets",
    "debt_to_assets": "Long-term debt / assets",
    "share_change": "Share count change (YoY)",
    "rev_growth_accel": "Revenue growth acceleration",
    "eps_up_streak": "Consecutive EPS increases",
    "log_mcap": "log market cap",
    "book_to_market": "Book / market",
    "earnings_yield": "Earnings yield",
    "sales_yield": "Sales / market cap",
    "ret_5d": "Return, 5 days pre-filing",
    "mom_1m": "1-month momentum",
    "mom_3m": "3-month momentum",
    "mom_12_1": "12-1 month momentum",
    "rel_mom_3m": "3-month momentum vs SPY",
    "vol_3m": "3-month volatility",
    "dist_52w_high": "Distance from 52-week high",
    "log_dollar_vol": "log dollar volume",
    "filing_lag_days": "Days from quarter end to filing",
    "is_10k": "Annual report (10-K)",
    "filed_month": "Filing month",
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
