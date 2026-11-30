# EDGAR Edge

**Can a company's SEC filing tell you whether its stock will beat the market over the next quarter?**

JCP Final Project · Isaac, Junghwan, Armaan

**Live dashboard:** [STREAMLIT_URL_HERE](https://jcp-final-project-3hdcfdeskvh3wsh7kkg7yt.streamlit.app/)

We scraped every 10-Q and 10-K filed by today's S&P 500 companies since 2010, joined them with daily prices, engineered 30 features (fundamentals, valuation, momentum), and trained classifiers to predict whether a stock beats SPY over the **63 trading days after a filing**.

## Results (test set 2023–2026, never seen during training or tuning)

| | Constant baseline | Final model (logistic regression) |
|---|---|---|
| AUC | 0.500 | **0.524** |
| Accuracy | 43.4% | **50.6%** |
| Balanced accuracy | 0.500 | **0.519** |
| Top-decile avg excess return | — | **+1.9%** (all filings: −0.8%) |
| Quarters where top-20% picks beat bottom-20% | — | **11 of 15** |

The signal is weak, as you'd expect for stock returns, but it's consistent. **Recommendation:** use the model as a ranking screen each earnings season to prioritize research, not as a buy signal.

## Data

| Source | What | How |
|---|---|---|
| [Wikipedia: S&P 500 companies](https://en.wikipedia.org/wiki/List_of_S%26P_500_companies) | tickers, GICS sector, SEC CIK | **web-scraped** (BeautifulSoup) |
| [SEC EDGAR XBRL API](https://www.sec.gov/edgar/sec-api-documentation) | revenue, earnings, balance sheet, cash flow for every 10-Q/10-K | scraped JSON, rate-limited to SEC rules |
| [Yahoo Finance](https://finance.yahoo.com) | daily prices, volume, stock splits | `yfinance` API |
| Yahoo Finance news | latest headlines per ticker | **web-scraped** (RSS + HTML fallback), dashboard only |

**One row = one 10-Q or 10-K filing by one company.** ~28k labeled filings from 493 companies, June 2010 – Aug 2026.
**Target:** `outperform = 1` if the stock's return from the first close *after* the filing through the next 63 trading days beats SPY's return over the same days.

## Method notes

- **No look-ahead:** features use only prices before the filing date; the return clock starts the trading day after.
- **Time-based split:** train 2010–19 · validate 2020–22 · test 2023–26, with 100-day purge gaps so no outcome window crosses a boundary.
- **Tuning:** 5-fold `TimeSeriesSplit` CV (with a gap) on the training set; preprocessing (winsorize → impute → scale → one-hot) lives inside the sklearn pipeline so it's re-fit on each fold.
- **Models:** constant baseline, logistic regression, KNN, decision tree, random forest, gradient boosting. Selection is by validation AUC; the test set is used once.
- **Caveats:** survivorship bias (today's index members), regime drift in the base rate, and size features that drift over time.

## Electives

- **Web scraping:** S&P 500 constituents (Wikipedia), SEC EDGAR filings, Yahoo Finance headlines
- **Advanced visualizations:** return-surface contour plots, 2-D class density contours, log transforms of skewed size features, sector ridgeline plot, clustered correlation heatmap
- Also uses: multiple merged data sources, logistic regression with precision/recall tradeoff analysis, feature importance

## About this branch

`main` holds only what Streamlit Community Cloud needs to run the dashboard. The scrapers, notebooks, report figures, and instructions for rebuilding the data from scratch are on the [`isaac/pipeline`](../../tree/isaac/pipeline) branch.

| Path | What |
|---|---|
| `app.py` | Streamlit dashboard |
| `artifacts/` | Trained model, test/live predictions, metrics, feature importance |
| `src/` | Feature definitions, plot styling, Yahoo news scraper |
| `.streamlit/config.toml` | Theme |

### Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Python 3.12. `scikit-learn` is pinned so `artifacts/model.joblib` unpickles correctly.
