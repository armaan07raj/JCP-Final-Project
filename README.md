# EDGAR Edge

**Can a company's SEC filing tell you whether its stock will beat the market over the next quarter?**

JCP Final Project · Isaac, Junghwan, Armaan

We scraped every 10-Q and 10-K filed by today's S&P 500 companies since 2010, joined them with daily prices, engineered 30 features (fundamentals, valuation, momentum), and trained classifiers to predict whether a stock beats SPY over the **63 trading days after a filing**.

**Live dashboard:** _TBD: Streamlit Community Cloud link_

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

## Electives

- **Web scraping:** S&P 500 constituents (Wikipedia), SEC EDGAR filings, Yahoo Finance headlines
- **Advanced visualizations:** return-surface contour plots, 2-D class density contours, log transforms of skewed size features, sector ridgeline plot, clustered correlation heatmap
- Also uses: multiple merged data sources, logistic regression with precision/recall tradeoff analysis, feature importance

## Repo layout

```
app.py                         Streamlit dashboard
src/
  universe.py                  scrape S&P 500 table from Wikipedia
  sec.py                       SEC EDGAR XBRL → one row per filing
  prices.py                    daily prices + split-corrected "as traded" prices
  news.py                      scrape Yahoo headlines + keyword sentiment
  collect.py                   runs all scrapers → data/raw/
  features.py                  feature lists, labels, Winsorizer transformer
  style.py                     shared chart style (matplotlib + plotly)
notebooks/
  01_data_cleaning_and_features.ipynb   clean, merge, groupby, engineer features
  02_eda.ipynb                          granularity / temporality / faithfulness + visualizations
  03_modeling.ipynb                     baseline + 5 models, CV tuning, one-time test eval
artifacts/                     fitted model + predictions the dashboard reads (committed)
reports/figures/               PNGs exported from the notebooks, for the slide deck
data/raw, data/processed       scraped + cleaned data (gitignored, rebuild below)
```

## How to run

```bash
python3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                 # set SEC_USER_AGENT to your name + email (SEC requires it)
```

**Dashboard only** (uses the committed artifacts):

```bash
streamlit run app.py
```

**Full pipeline from scratch** (~10 minutes for the scrape):

```bash
python -m src.collect                # scrape Wikipedia, SEC, Yahoo → data/raw/
jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_cleaning_and_features.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_modeling.ipynb
```

`python -m src.collect --limit 20` scrapes just 20 companies for a quick test.

## Method notes

- **No look-ahead:** features use only prices before the filing date; the return clock starts the trading day after.
- **Time-based split:** train 2010–19 · validate 2020–22 · test 2023–26, with 100-day purge gaps so no outcome window crosses a boundary.
- **Tuning:** 5-fold `TimeSeriesSplit` CV (with a gap) on the training set; preprocessing (winsorize → impute → scale → one-hot) lives inside the sklearn pipeline so it's re-fit on each fold.
- **Models:** constant baseline, logistic regression, KNN, decision tree, random forest, gradient boosting. Selection is by validation AUC; the test set is used once.
- **Caveats:** survivorship bias (today's index members), regime drift in the base rate, and size features that drift over time (see notebook 03 for why the decision tree fails).

## Git workflow

- Work on your own branch (`git checkout -b <name>/<feature>`), open a PR into `main`, and have a teammate review it.
- Write real commit messages. Don't commit raw data or `.env`.

## Deploying

Streamlit Community Cloud → New app → this repo → main file `app.py` → Advanced settings → Python 3.12.
