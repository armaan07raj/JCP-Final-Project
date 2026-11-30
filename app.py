"""EDGAR Edge: Streamlit dashboard.  Run:  streamlit run app.py"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import style
from src.features import CATEGORICAL, DEFINITIONS, NUMERIC, TARGET, Winsorizer, label  # noqa: F401 (Winsorizer needed to unpickle)

ART = Path(__file__).parent / "artifacts"

st.set_page_config(page_title="EDGAR Edge", page_icon="📑", layout="wide")

st.markdown(
    f"""
    <style>
      .block-container {{padding-top: 3.4rem; max-width: 1250px;}}
      h1, h2, h3 {{letter-spacing: -0.01em;}}
      .kpi {{border: 1px solid {style.GRID}; border-radius: 14px; padding: 14px 18px; background: white;}}
      .kpi .v {{font-size: 1.75rem; font-weight: 650; color: {style.INK}; line-height: 1.2;}}
      .kpi .l {{font-size: 0.82rem; color: {style.MUTED};}}
      .eyebrow {{text-transform: uppercase; letter-spacing: .08em; font-size: .75rem; color: {style.ACCENT}; font-weight: 600;}}
      .muted {{color: {style.MUTED}; font-size: .9rem;}}
      .stTabs [data-baseweb="tab-list"] {{gap: 6px;}}
      .stTabs [data-baseweb="tab"] {{padding: 8px 14px;}}
    </style>
    """,
    unsafe_allow_html=True,
)

# Every term the dashboard uses, defined once. Grouped so a reader can scan it top to bottom.
GLOSSARY = {
    "Market and filings": [
        ("SEC", "The US government agency that controls the stock market."),
        ("EDGAR", "The SEC's public database of company reports."),
        ("Filing", "A report that a company sends to the SEC."),
        ("10-Q", "A quarterly filing. Companies send three each year."),
        ("10-K", "An annual filing. Companies send one each year."),
        ("S&P 500", "A list of 500 large US companies."),
        ("SPY", "A fund that holds the S&P 500 companies. We use SPY as \"the market.\""),
        ("Ticker", "The short code for a stock, for example NVDA."),
        ("Sector", "The industry group of a company, for example Technology or Energy."),
        ("Trading day", "A day that the stock market is open. 63 trading days is about one quarter."),
        ("Earnings season", "The weeks after each quarter ends, when most companies send their filings."),
    ],
    "Company numbers": [
        ("Revenue", "Money that a company gets from sales."),
        ("Profit", "Revenue minus all costs."),
        ("Assets", "Everything that a company owns."),
        ("Liabilities", "Everything that a company owes."),
        ("Market cap", "Share price times the number of shares. It shows the size of a company."),
        ("YoY", "Year over year: this quarter compared to the same quarter one year earlier."),
        ("Log scale", "A scale where each step multiplies the value. It makes very large and very small companies easier to compare."),
    ],
    "Stock prices": [
        ("Price change", "The percent change in a stock's price over a period of time."),
        ("Volatility", "How much a stock's price goes up and down from day to day."),
        ("Return vs SPY", "The stock's price change minus SPY's price change over the same 63 trading days."),
        ("Beat SPY", "The return vs SPY is above zero."),
        ("Headline tone", "The number of positive words minus the number of negative words in news headlines."),
    ],
    "Data science": [
        ("Feature", "One input to the model, for example revenue growth. The model uses 30 features."),
        ("Model", "A logistic regression that uses the features to predict if a stock will beat SPY."),
        ("Model score", "The model's probability that a stock will beat SPY. 0.5 means no signal."),
        ("Cutoff", "The model score above which the model predicts \"beat SPY.\" The default cutoff is 0.5."),
        ("Training set", "Filings from 2010–2019. The model learns from this data."),
        ("Validation set", "Filings from 2020–2022. We use this data to choose the best model."),
        ("Test set", "Filings from 2023–2026. We use this data one time, at the end, to measure the model."),
        ("Baseline", "A simple model that always guesses the most common answer. A good model must do better."),
        ("Cross-validation", "We split the training set into 5 parts in time order. We train on earlier parts and check on later parts."),
        ("AUC", "How well the model ranks stocks that beat SPY above stocks that do not. 0.5 is a random guess. 1.0 is perfect."),
        ("Accuracy", "The percent of all predictions that are correct."),
        ("Precision", "Of the filings that the model selects, the percent that beat SPY."),
        ("Recall", "Of all filings that beat SPY, the percent that the model selects."),
        ("Confusion matrix", "A table that counts correct and incorrect predictions."),
        ("Feature importance", "How much the AUC drops when we randomly mix up one feature. A bigger drop means the model uses that feature more."),
        ("Percentile", "A rank from 0% to 100% inside a group. The 90th percentile is higher than 90% of the group."),
        ("Score group", "Filings split into groups of equal size by a value. Group 1 has the lowest values."),
        ("Logistic regression, KNN, decision tree, random forest, gradient boosting",
         "Five common types of model. We tested all five and chose the one with the best validation AUC."),
    ],
}


# ----------------------------------------------------------------------------- data
@st.cache_resource
def load_model():
    return joblib.load(ART / "model.joblib")


@st.cache_data
def load_data():
    metrics = json.loads((ART / "metrics.json").read_text())
    test = pd.read_parquet(ART / "test_predictions.parquet")
    live = pd.read_parquet(ART / "live_predictions.parquet")
    explore = pd.read_parquet(ART / "explore.parquet")
    imp = pd.read_csv(ART / "feature_importance.csv")
    return metrics, test, live, explore, imp


@st.cache_data(ttl=3600, show_spinner=False)
def prices_for(ticker: str, start: str) -> pd.DataFrame:
    import yfinance as yf

    try:
        d = yf.download([ticker, "SPY"], start=start, auto_adjust=True, progress=False)["Close"]
        return d.dropna()
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=1800, show_spinner=False)
def headlines_for(ticker: str) -> pd.DataFrame:
    from src.news import recent_news

    try:
        return recent_news(ticker)
    except Exception:
        return pd.DataFrame()


model = load_model()
metrics, test, live, explore, importance = load_data()
best = metrics["selected_model"]
tm = metrics["test"][best]
BASE_RATE = metrics["splits"]["test"]["beat_rate"]


def fig_style(fig, height=380, title=None, subtitle=None):
    fig.update_layout(**style.PLOTLY_LAYOUT, height=height)
    if title:
        text = f"<b>{title}</b>" + (f"<br><span style='font-size:12px;color:{style.MUTED}'>{subtitle}</span>" if subtitle else "")
        fig.update_layout(title=dict(text=text, x=0, xanchor="left", font=dict(size=16)), margin=dict(t=70))
    return fig


def kpi(col, value, text):
    col.markdown(f"<div class='kpi'><div class='v'>{value}</div><div class='l'>{text}</div></div>", unsafe_allow_html=True)


def quintile_returns(data: pd.DataFrame, col: str) -> pd.Series:
    q = data.groupby("filed_year")[col].transform(
        lambda s: pd.qcut(s.rank(method="first"), 5, labels=False) if s.notna().sum() >= 25 else np.nan)
    return data.groupby(q)["excess_ret"].mean().rename(index=lambda i: f"Group {int(i) + 1}")


# ----------------------------------------------------------------------------- header
st.markdown("<div class='eyebrow'>JCP Final Project · Isaac, Junghwan, Armaan</div>", unsafe_allow_html=True)
st.title("EDGAR Edge")
st.markdown("#### Can a company's SEC filing tell you if its stock will beat the market next quarter?")
st.markdown(
    f"<span class='muted'>We collected every 10-Q and 10-K that current S&P 500 companies sent since 2010 "
    f"({len(explore):,} filings). We matched each filing with stock prices. "
    f"Then we trained a model to rank filings by how likely the stock is to beat SPY in the next 63 trading days.</span>",
    unsafe_allow_html=True,
)

g1, g2 = st.columns(2)
with g1.expander("Key terms: read these first"):
    for group, terms in GLOSSARY.items():
        st.markdown(f"**{group}**")
        st.markdown("\n".join(f"- **{t}:** {d}" for t, d in terms))
with g2.expander("Feature definitions"):
    st.markdown("\n".join(f"- **{label(f)}:** {DEFINITIONS[f]}" for f in NUMERIC + CATEGORICAL))

st.write("")
c = st.columns(4)
kpi(c[0], f"{len(explore):,}", f"filings · {explore['ticker'].nunique()} companies · 2010–2026")
kpi(c[1], f"{tm['AUC']:.3f}", "AUC on the test set (random guess = 0.500)")
dec = metrics["decile_excess"]
kpi(c[2], f"{dec['10']:+.1%}",
    f"average return vs SPY for the top 10% of model scores (all filings: {test['excess_ret'].mean():+.1%})")
spread = pd.Series(metrics["test_quarterly_spread"])
kpi(c[3], f"{(spread > 0).sum()} / {len(spread)}", "test-set quarters where the top 20% of model scores beat the bottom 20%")
st.write("")

tabs = st.tabs(["This quarter's picks", "Company lookup", "Explore the data", "Model results", "How it works"])

# ============================================================================ 1. this quarter's picks
with tabs[0]:
    st.subheader("This quarter's filings, ranked by model score")
    st.markdown(
        f"<span class='muted'>This table shows the latest filing for each S&P 500 company "
        f"(filed {live['filed'].min():%b %d} – {live['filed'].max():%b %d, %Y}). "
        f"These filings are too new to have a 63-day result. "
        f"A higher model score means the stock is more likely to beat SPY. "
        f"Use this list to choose companies to research, not stocks to buy.</span>",
        unsafe_allow_html=True,
    )
    f1, f2 = st.columns([2, 1])
    sectors = f1.multiselect("Sectors", sorted(live["sector"].unique()), placeholder="All sectors")
    view = f2.radio("Show", ["Top 15", "Bottom 15", "All"], horizontal=True)

    lv = live if not sectors else live[live["sector"].isin(sectors)]
    lv = lv.assign(pct=lv["prob"].rank(pct=True)).sort_values("prob", ascending=False)
    if view == "Top 15":
        lv = lv.head(15)
    elif view == "Bottom 15":
        lv = lv.tail(15).iloc[::-1]

    left, right = st.columns([1.6, 1])
    with left:
        table = lv[["ticker", "name", "sector", "filed", "prob", "rev_growth", "mom_3m"]].copy()
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            height=min(38 * len(table) + 40, 620),
            column_config={
                "ticker": st.column_config.TextColumn("Ticker", width="small"),
                "name": st.column_config.TextColumn("Company", width="medium"),
                "sector": st.column_config.TextColumn("Sector", width="medium"),
                "filed": st.column_config.DateColumn("Filed", format="MMM D", width="small"),
                "prob": st.column_config.ProgressColumn("Model score", min_value=0.3, max_value=0.7, format="%.3f"),
                "rev_growth": st.column_config.NumberColumn(label("rev_growth"), format="percent"),
                "mom_3m": st.column_config.NumberColumn(label("mom_3m"), format="percent"),
            },
        )
    with right:
        by_sector = live.groupby("sector")["prob"].mean().sort_values()
        fig = go.Figure(go.Bar(
            x=by_sector.values - 0.5, y=by_sector.index, base=0.5, orientation="h",
            marker_color=[style.UP if v > 0.5 else style.DOWN for v in by_sector.values],
            hovertemplate="%{y}: %{x:.3f}<extra></extra>",
        ))
        fig.add_vline(x=0.5, line_color=style.INK, line_width=1)
        fig_style(fig, 480, "Average model score by sector", "latest filings · 0.5 = no signal")
        fig.update_xaxes(title="")
        st.plotly_chart(fig, width="stretch")

    st.caption(
        f"How much to trust these scores: in the test set, the top 10% of model scores beat SPY "
        f"{metrics['test_threshold_table'][1]['precision (hit rate)']:.0%} of the time. "
        f"All filings in the test set beat SPY {BASE_RATE:.0%} of the time. "
        "The model gives a small advantage, not a guarantee. This is not investment advice."
    )

# ============================================================================ 2. company lookup
with tabs[1]:
    names = (pd.concat([live, test])[["ticker", "name"]].drop_duplicates("ticker").sort_values("ticker"))
    options = names["ticker"].tolist()
    default = options.index("NVDA") if "NVDA" in options else 0
    tk = st.selectbox("Company", options, index=default,
                      format_func=lambda t: f"{t} · {names.set_index('ticker').loc[t, 'name']}")

    hist = test[test["ticker"] == tk].sort_values("filed")
    cur = live[live["ticker"] == tk]
    latest = cur.iloc[0] if len(cur) else (hist.iloc[-1] if len(hist) else None)

    a, b = st.columns([1.7, 1])
    with a:
        px_df = prices_for(tk.replace(".", "-"), "2022-10-01")
        fig = go.Figure()
        if not px_df.empty and tk.replace(".", "-") in px_df:
            s = px_df[tk.replace(".", "-")]
            fig.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines", line=dict(color=style.INK, width=1.6),
                                     name=tk, hovertemplate="%{x|%b %d %Y}: $%{y:,.2f}<extra></extra>"))
            pts = pd.concat([hist, cur])
            yv = s.reindex(pd.to_datetime(pts["filed"]), method="nearest").values
            fig.add_trace(go.Scatter(
                x=pts["filed"], y=yv, mode="markers", name="filings",
                marker=dict(size=13, color=pts["prob"], colorscale=[[0, style.DOWN], [0.5, "#e8e9ef"], [1, style.UP]],
                            cmin=0.4, cmax=0.6, line=dict(color=style.INK, width=1),
                            colorbar=dict(title="model score", thickness=10, len=0.6)),
                customdata=np.stack([pts["form"], pts["prob"], pts["excess_ret"].fillna(np.nan)], axis=1),
                hovertemplate="%{x|%b %d %Y} %{customdata[0]}<br>model score %{customdata[1]:.3f}"
                              "<br>actual return vs SPY %{customdata[2]:+.1%}<extra></extra>",
            ))
            fig_style(fig, 420, f"{tk} price, with each filing colored by model score",
                      "green = model expects the stock to beat SPY · hover over a dot to see the actual result")
            fig.update_layout(showlegend=False)
        else:
            fig_style(fig, 420, "Price data is not available now")
        st.plotly_chart(fig, width="stretch")

    with b:
        if latest is not None:
            st.markdown("<div class='eyebrow'>Try the model</div>", unsafe_allow_html=True)
            st.markdown(f"**Latest filing:** {latest['form']} filed {pd.Timestamp(latest['filed']):%b %d, %Y}. "
                        "Move the sliders to see how the model score changes.")
            row = latest[NUMERIC + CATEGORICAL].to_frame().T.copy()
            for col_ in NUMERIC:
                row[col_] = pd.to_numeric(row[col_], errors="coerce")

            def slider(col_, lo, hi, step, fmt="%.2f"):
                v = row[col_].iloc[0]
                v = float(np.clip(v if pd.notna(v) else 0.0, lo, hi))
                row[col_] = st.slider(label(col_), lo, hi, v, step, format=fmt, key=f"{tk}-{col_}",
                                      help=DEFINITIONS[col_])

            slider("rev_growth", -0.5, 1.0, 0.01)
            slider("mom_3m", -0.5, 0.8, 0.01)
            slider("leverage", 0.0, 1.2, 0.01)
            slider("share_change", -0.15, 0.15, 0.005, "%.3f")

            base_p = float(model.predict_proba(latest[NUMERIC + CATEGORICAL].to_frame().T.astype({c: float for c in NUMERIC}))[:, 1][0])
            new_p = float(model.predict_proba(row)[:, 1][0])
            g = go.Figure(go.Indicator(
                mode="gauge+number+delta", value=new_p, number=dict(valueformat=".3f"),
                delta=dict(reference=base_p, valueformat=".3f",
                           increasing=dict(color=style.UP), decreasing=dict(color=style.DOWN)),
                gauge=dict(axis=dict(range=[0.3, 0.7]), bar=dict(color=style.ACCENT, thickness=0.3),
                           steps=[dict(range=[0.3, 0.5], color="#fbe3e4"), dict(range=[0.5, 0.7], color="#dcf3ea")],
                           threshold=dict(line=dict(color=style.INK, width=2), value=0.5)),
            ))
            g.update_layout(**{k: v for k, v in style.PLOTLY_LAYOUT.items() if k not in ("xaxis", "yaxis")},
                            height=220)
            g.update_layout(margin=dict(t=20, b=0, l=20, r=20))
            st.plotly_chart(g, width="stretch")
            pct_rank = (live["prob"] < new_p).mean()
            st.caption(f"This model score is higher than {pct_rank:.0%} of this quarter's filings.")

    st.markdown("##### Latest Yahoo Finance headlines (collected live)")
    news = headlines_for(tk.replace(".", "-"))
    if news.empty:
        st.caption("Yahoo Finance is not available now.")
    else:
        tone = news["sentiment"].sum()
        st.caption(f"Headline tone of the latest {len(news)} headlines: "
                   f"{'positive' if tone > 0 else 'negative' if tone < 0 else 'neutral'} ({tone:+d}). "
                   "The model does not use headlines. "
                   "Yahoo keeps only about 20 recent headlines, so there is no history to train on.")
        for _, r in news.head(8).iterrows():
            dot = "🟢" if r["sentiment"] > 0 else "🔴" if r["sentiment"] < 0 else "⚪"
            when = pd.Timestamp(r["published"]).strftime("%b %d") if pd.notna(r.get("published")) else ""
            st.markdown(f"{dot} [{r['title']}]({r['link']}) <span class='muted'>{when}</span>", unsafe_allow_html=True)

# ============================================================================ 3. explore the data
with tabs[2]:
    st.subheader("Which features relate to beating SPY?")
    yr = st.slider("Filing years", int(explore["filed_year"].min()), int(explore["filed_year"].max()), (2010, 2026))
    ex = explore[explore["filed_year"].between(*yr)]

    feats = [c for c in NUMERIC if c not in ("filed_month", "is_10k")]
    l, r = st.columns(2)
    with l:
        feat = st.selectbox("Feature", feats, index=feats.index("vol_3m"), format_func=label)
        st.caption(DEFINITIONS[feat])
        q = quintile_returns(ex, feat)
        fig = go.Figure(go.Bar(x=q.index, y=q.values, marker_color=[style.UP if v > 0 else style.DOWN for v in q.values],
                               hovertemplate="%{x}: %{y:+.2%}<extra></extra>"))
        fig_style(fig, 400, f"Average return vs SPY by {label(feat).lower()}",
                  "5 score groups, made inside each year · Group 1 = lowest, Group 5 = highest")
        fig.update_yaxes(tickformat="+.1%")
        st.plotly_chart(fig, width="stretch")
    with r:
        c1, c2 = st.columns(2)
        fx = c1.selectbox("x-axis", feats, index=feats.index("mom_12_1"), format_func=label)
        fy = c2.selectbox("y-axis", feats, index=feats.index("earnings_yield"), format_func=label)
        d2 = ex[[fx, fy, "excess_ret", "filed_year"]].dropna().copy()
        for cc in {fx, fy}:
            d2[cc + "_p"] = d2.groupby("filed_year")[cc].rank(pct=True)
        fig = go.Figure(go.Histogram2dContour(
            x=d2[fx + "_p"], y=d2[fy + "_p"], z=d2["excess_ret"].clip(-0.5, 0.5), histfunc="avg",
            nbinsx=12, nbinsy=12, colorscale=[[0, style.DOWN], [0.5, "#f6f7fb"], [1, style.UP]], zmid=0,
            contours=dict(coloring="heatmap", showlines=True), line=dict(width=0.4, color=style.INK),
            colorbar=dict(title="return vs SPY", tickformat="+.0%", thickness=10),
            hovertemplate="x %{x:.0%}, y %{y:.0%}<br>average return vs SPY %{z:+.2%}<extra></extra>",
        ))
        fig_style(fig, 400, "Average return vs SPY for two features",
                  "each axis shows the feature's percentile inside its year")
        fig.update_xaxes(title=label(fx) + " (percentile)", tickformat=".0%", showgrid=False)
        fig.update_yaxes(title=label(fy) + " (percentile)", tickformat=".0%", showgrid=False)
        st.plotly_chart(fig, width="stretch")

    sec = ex.groupby("sector").agg(beat=(TARGET, "mean"), excess=("excess_ret", "median"), n=(TARGET, "size"))
    sec = sec.sort_values("beat")
    fig = px.violin(ex.assign(excess_ret=ex["excess_ret"].clip(-0.6, 0.6)), x="excess_ret", y="sector",
                    orientation="h", category_orders={"sector": sec.index[::-1].tolist()},
                    color_discrete_sequence=[style.ACCENT], points=False)
    fig.update_traces(side="positive", width=1.8, meanline_visible=True, line_width=1, fillcolor="rgba(61,90,254,.25)")
    fig.add_vline(x=0, line_dash="dash", line_color=style.INK, line_width=1)
    fig_style(fig, 520, "Spread of 63-day return vs SPY by sector",
              "a taller shape means more filings at that value · values limited to ±60% · line = average")
    fig.update_xaxes(tickformat="+.0%", title="")
    fig.update_yaxes(title="")
    st.plotly_chart(fig, width="stretch")
    st.info("**Takeaway:** the signal is weak. Small companies with high volatility and large price changes "
            "beat SPY more often than average companies. One reason is that these stocks have more risk. "
            "Another reason is that our list has only today's S&P 500 companies, and all of them did well.")

# ============================================================================ 4. model results
with tabs[3]:
    st.subheader("How well does the model work on data it did not see?")
    vt = pd.DataFrame(metrics["validation"]).T
    l, r = st.columns([1, 1.1])
    with l:
        vt_sorted = vt.sort_values("AUC")
        fig = go.Figure(go.Bar(
            y=vt_sorted.index, x=vt_sorted["AUC"] - 0.5, base=0.5, orientation="h",
            marker_color=[style.ACCENT if n == best else (style.UP if v > 0.5 else style.MUTED)
                          for n, v in vt_sorted["AUC"].items()],
            text=[f"{v:.3f}" for v in vt_sorted["AUC"]], textposition="outside",
            hovertemplate="%{y}: AUC %{text}<extra></extra>",
        ))
        fig.add_vline(x=0.5, line_color=style.INK, line_width=1)
        fig_style(fig, 380, "AUC on the validation set (2020–2022)",
                  f"settings chosen with 5-part cross-validation · chosen model: {best}")
        fig.update_xaxes(range=[0.48, max(0.55, vt["AUC"].max() + 0.01)])
        st.plotly_chart(fig, width="stretch")
    with r:
        d = pd.Series(metrics["decile_excess"]).astype(float)
        d.index = d.index.astype(int)
        fig = go.Figure(go.Bar(x=d.index, y=d.values, marker_color=[style.UP if v > 0 else style.DOWN for v in d.values],
                               hovertemplate="Group %{x}: %{y:+.2%}<extra></extra>"))
        fig.add_hline(y=test["excess_ret"].mean(), line_dash="dash", line_color=style.MUTED,
                      annotation_text="all filings", annotation_position="bottom left")
        fig_style(fig, 380, "Test set (2023–2026): average return vs SPY by model score",
                  "10 score groups · Group 1 = lowest model score, Group 10 = highest")
        fig.update_yaxes(tickformat="+.1%")
        fig.update_xaxes(dtick=1)
        st.plotly_chart(fig, width="stretch")

    st.markdown("##### Choose how many filings to select")
    top = st.slider("Select only the filings in the top X% of model scores", 1, 100, 10, format="%d%%")
    cut = np.quantile(test["prob"], 1 - top / 100)
    sel = test[test["prob"] >= cut]
    k = st.columns(4)
    kpi(k[0], f"{len(sel):,}", "filings selected")
    kpi(k[1], f"{sel[TARGET].mean():.1%}", f"precision: percent that beat SPY (all filings: {BASE_RATE:.0%})")
    kpi(k[2], f"{sel[TARGET].sum() / test[TARGET].sum():.1%}", "recall: percent of all filings that beat SPY")
    kpi(k[3], f"{sel['excess_ret'].mean():+.2%}", "average 63-day return vs SPY")
    st.caption("A smaller selection gives higher precision and lower recall. "
               "A team with little research time should select fewer filings.")

    l, r = st.columns([1, 1.25])
    with l:
        cm = np.array(metrics["confusion_matrix"])
        fig = go.Figure(go.Heatmap(
            z=cm, x=["predicted: did not beat SPY", "predicted: beat SPY"],
            y=["actual: did not beat SPY", "actual: beat SPY"],
            colorscale=[[0, "#eef1ff"], [1, style.ACCENT]], showscale=False,
            text=[[f"{v:,}<br>{v / cm.sum():.0%}" for v in row] for row in cm], texttemplate="%{text}",
            textfont=dict(size=15),
        ))
        fig_style(fig, 360, "Confusion matrix (test set, cutoff 0.5)",
                  f"accuracy {tm['accuracy']:.1%} · baseline accuracy "
                  f"{metrics['test'][next(iter(metrics['test']))]['accuracy']:.1%}")
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_xaxes(showgrid=False)
        st.plotly_chart(fig, width="stretch")
    with r:
        imp = importance.head(10).iloc[::-1].assign(label=lambda x: x["feature"].map(label))
        fig = go.Figure(go.Bar(x=imp["importance"], y=imp["label"], orientation="h", marker_color=style.ACCENT,
                               error_x=dict(array=imp["std"], color=style.MUTED, thickness=1),
                               hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
        fig_style(fig, 360, "Feature importance: top 10", "drop in AUC when we randomly mix up one feature")
        st.plotly_chart(fig, width="stretch")

    sq = pd.Series(metrics["test_quarterly_spread"])
    fig = go.Figure(go.Bar(x=sq.index, y=sq.values, marker_color=[style.UP if v > 0 else style.DOWN for v in sq.values],
                           hovertemplate="%{x}: %{y:+.2%}<extra></extra>"))
    fig.add_hline(y=sq.mean(), line_dash="dash", line_color=style.ACCENT,
                  annotation_text=f"average {sq.mean():+.1%}", annotation_position="top left")
    fig_style(fig, 320, "Does the model work in every quarter?",
              "each bar: return vs SPY of the top 20% of model scores minus the bottom 20%")
    fig.update_yaxes(tickformat="+.0%")
    st.plotly_chart(fig, width="stretch")

# ============================================================================ 5. how it works
with tabs[4]:
    st.subheader("Steps")
    steps = [
        ("1 · Collect", "Wikipedia gives tickers, sectors, and SEC IDs. EDGAR gives every 10-Q and 10-K since 2009. "
                        "Yahoo Finance gives prices and headlines."),
        ("2 · Clean and match", "Remove repeated and unusual filings. Fill in missing liabilities. "
                                "Correct prices for stock splits. Match each filing to prices on its filing date."),
        ("3 · Make features", "30 features: growth, margins, debt, share count, value, price change, "
                              "volatility, and each company compared to its own history."),
        ("4 · Train", "A baseline, logistic regression, KNN, decision tree, random forest, and gradient boosting. "
                      "Cross-validation chooses the settings."),
        ("5 · Test one time", "Training set 2010–19 · validation set 2020–22 · test set 2023–26. "
                              "Gaps between sets stop any 63-day period from crossing into the next set."),
    ]
    cols = st.columns(len(steps))
    for col_, (h, t) in zip(cols, steps):
        col_.markdown(f"<div class='kpi' style='height:100%'><div style='font-weight:650;color:{style.ACCENT}'>{h}</div>"
                      f"<div class='muted' style='margin-top:6px'>{t}</div></div>", unsafe_allow_html=True)
    st.write("")
    l, r = st.columns(2)
    with l:
        st.markdown("##### What the model predicts")
        st.markdown(
            "For each filing, we buy the stock at the close of the first trading day **after** the filing is public. "
            "We hold it for 63 trading days. "
            "**The label is 1 if the stock beat SPY over those days, and 0 if it did not.** "
            "Each feature uses only data from before the filing date."
        )
        st.markdown("##### Limits of this project")
        st.markdown(
            "- **Only current companies:** the list has today's S&P 500 companies. "
            "It leaves out companies that failed or left the S&P 500.\n"
            "- **The market changes over time:** 54% of 2010–19 filings beat SPY. "
            "Only 43% of 2023–26 filings beat SPY, because a few very large companies drove the market.\n"
            "- **Weak signal:** filings that beat SPY and filings that do not look very similar in the data. "
            "The model is right only a little more often than a random guess, but it is right consistently."
        )
    with r:
        st.markdown("##### Data sets")
        sp = pd.DataFrame(metrics["splits"]).T
        sp["beat_rate"] = sp["beat_rate"].astype(float).map("{:.1%}".format)
        st.dataframe(sp.rename(columns={"rows": "Filings", "from": "From", "to": "To", "beat_rate": "Beat SPY"}),
                     width="stretch")
        st.markdown("##### Recommendation")
        st.success("Use the model to rank new filings **each earnings season**. "
                   "Research the top 10% of model scores first. "
                   "Be careful with the lowest model scores. "
                   "Do not act on one prediction alone.")
