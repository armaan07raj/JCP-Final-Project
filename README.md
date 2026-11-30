# EDGAR Edge

**Can a company's SEC filing tell you whether its stock will beat the market over the next quarter?**

JCP Final Project · Isaac, Junghwan, Armaan

**Live dashboard:** [STREAMLIT_URL_HERE](STREAMLIT_URL_HERE)

This branch holds only what Streamlit Community Cloud needs to run the dashboard. The scrapers, notebooks, and full write-up are on the [`isaac/pipeline`](../../tree/isaac/pipeline) branch.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Python 3.12. `scikit-learn` is pinned so `artifacts/model.joblib` unpickles correctly.

## Contents

| Path | What |
|---|---|
| `app.py` | Streamlit dashboard |
| `artifacts/` | Trained model, test/live predictions, metrics, feature importance |
| `src/` | Feature definitions, plot styling, Yahoo news scraper |
| `.streamlit/config.toml` | Theme |
