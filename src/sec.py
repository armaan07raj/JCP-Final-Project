"""SEC EDGAR collection: pull XBRL company facts and flatten them to one row per 10-Q/10-K filing.

EDGAR allows at most 10 requests/sec and requires a User-Agent (see .env.example).
"""
import threading
import time

import numpy as np
import pandas as pd
import requests

from src.config import SEC_USER_AGENT

HEADERS = {"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"}
FORMS = {"10-Q", "10-K"}

# Each feature tries several XBRL tags in priority order (companies tag the same thing differently).
DURATION_CONCEPTS = {
    "revenue": [
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "SalesRevenueNet",
        "SalesRevenueGoodsNet",
    ],
    "net_income": ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"],
    "op_income": ["OperatingIncomeLoss"],
    "eps": ["EarningsPerShareDiluted", "EarningsPerShareBasic"],
    "diluted_shares": ["WeightedAverageNumberOfDilutedSharesOutstanding"],
}
CASHFLOW_CONCEPTS = {"ocf": ["NetCashProvidedByUsedInOperatingActivities"]}  # reported year-to-date
INSTANT_CONCEPTS = {
    "assets": ["Assets"],
    "liabilities": ["Liabilities"],
    "equity": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"],
    "lt_debt": ["LongTermDebtNoncurrent", "LongTermDebt"],
}

_lock = threading.Lock()
_last_call = [0.0]
MIN_INTERVAL = 0.12  # ~8 req/s, under SEC's 10/s cap


def _get_json(url: str) -> dict | None:
    for attempt in range(4):
        with _lock:  # global rate limiter across threads
            wait = MIN_INTERVAL - (time.time() - _last_call[0])
            if wait > 0:
                time.sleep(wait)
            _last_call[0] = time.time()
        resp = requests.get(url, headers=HEADERS, timeout=60)
        if resp.status_code == 404:
            return None
        if resp.status_code in (429, 503):
            time.sleep(2 ** attempt)
            continue
        resp.raise_for_status()
        return resp.json()
    return None


def company_facts(cik: str) -> dict | None:
    return _get_json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json")


def _facts_frame(facts: dict, taxonomy: str, concepts: dict[str, list[str]]) -> pd.DataFrame:
    """Long table of every reported value for the requested concepts."""
    frames = []
    tax = facts.get("facts", {}).get(taxonomy, {})
    for group, tags in concepts.items():
        for priority, tag in enumerate(tags):
            if tag not in tax:
                continue
            for unit, vals in tax[tag]["units"].items():
                df = pd.DataFrame(vals)
                df["group"], df["tag"], df["priority"], df["unit"] = group, tag, priority, unit
                frames.append(df)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df = df[df["form"].isin(FORMS)].copy()
    df["end"] = pd.to_datetime(df["end"], errors="coerce")
    if "start" in df:
        df["start"] = pd.to_datetime(df["start"], errors="coerce")
        df["days"] = (df["end"] - df["start"]).dt.days
    return df


def _pick(df: pd.DataFrame, end_col: str = "period_end") -> pd.Series:
    """Highest-priority tag's value per (accn, group)."""
    if df.empty:
        return pd.Series(dtype=float)
    df = df.sort_values(["accn", "group", "priority"])
    return df.drop_duplicates(["accn", "group"]).set_index(["accn", "group"])["val"]


def parse_filings(facts: dict) -> pd.DataFrame:
    """Flatten company facts into one row per 10-Q/10-K filing (accession number)."""
    dur = _facts_frame(facts, "us-gaap", DURATION_CONCEPTS)
    inst = _facts_frame(facts, "us-gaap", INSTANT_CONCEPTS)
    cf = _facts_frame(facts, "us-gaap", CASHFLOW_CONCEPTS)
    dei = _facts_frame(facts, "dei", {"shares_out": ["EntityCommonStockSharesOutstanding"]})
    if dur.empty or inst.empty:
        return pd.DataFrame()

    # Filing metadata: balance-sheet date of each filing = its period end.
    meta = (
        inst[inst["group"] == "assets"]
        .groupby("accn")
        .agg(period_end=("end", "max"), form=("form", "first"), filed=("filed", "first"),
             fy=("fy", "first"), fp=("fp", "first"))
    )
    if meta.empty:
        return pd.DataFrame()

    def attach(df):
        return df.merge(meta[["period_end", "form"]], left_on="accn", right_index=True, suffixes=("", "_f"))

    # Flow items: 3-month value for 10-Q, 12-month value for 10-K, plus the same period a year earlier.
    d = attach(dur)
    is_q = d["form_f"] == "10-Q"
    right_len = np.where(is_q, d["days"].between(80, 100), d["days"].between(350, 380))
    d = d[right_len]
    cur = d[d["end"] == d["period_end"]]
    lag = (d["period_end"] - d["end"]).dt.days
    prior = d[lag.between(355, 375)]

    # Cash flow is year-to-date: keep its length so we can annualize.
    c = attach(cf) if not cf.empty else cf
    if not c.empty:
        c = c[c["end"] == c["period_end"]].sort_values(["accn", "priority", "days"])
        c = c.drop_duplicates("accn").set_index("accn")[["val", "days"]]

    i = attach(inst)
    i_cur = i[i["end"] == i["period_end"]]

    out = meta.copy()
    for name, series in (("", _pick(cur)), ("_prior", _pick(prior)), ("", _pick(i_cur))):
        if series.empty:
            continue
        wide = series.unstack("group")
        wide.columns = [f"{col}{name}" for col in wide.columns]
        out = out.join(wide, how="left")

    if not c.empty:
        out = out.join(c.rename(columns={"val": "ocf", "days": "ocf_days"}), how="left")

    if not dei.empty:
        shares = dei.sort_values("end").drop_duplicates("accn", keep="last").set_index("accn")["val"]
        out = out.join(shares.rename("shares_out"), how="left")

    out = out.reset_index()
    out["cik"] = str(facts.get("cik", "")).zfill(10)
    return out
