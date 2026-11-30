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
from src.features import CATEGORICAL, NUMERIC, TARGET, Winsorizer, label  # noqa: F401 (Winsorizer needed to unpickle)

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
    return data.groupby(q)["excess_ret"].mean().rename(index=lambda i: f"Q{int(i) + 1}")


# ----------------------------------------------------------------------------- header
st.markdown("<div class='eyebrow'>JCP Final Project · Isaac, Junghwan, Armaan</div>", unsafe_allow_html=True)
st.title("EDGAR Edge")
st.markdown(
    "#### Can a company's SEC filing tell you whether its stock will beat the market over the next quarter?"
)
st.markdown(
    f"<span class='muted'>We scraped every 10-Q and 10-K filed by today's S&P 500 since 2010 "
    f"({len(explore):,} filings), joined them with prices, and trained a model to rank which filings come before "
    f"a stock beats SPY over the following 63 trading days.</span>",
    unsafe_allow_html=True,
)
st.write("")
c = st.columns(4)
kpi(c[0], f"{len(explore):,}", f"filings · {explore['ticker'].nunique()} companies · 2010–2026")
kpi(c[1], f"{tm['AUC']:.3f}", "test AUC (coin flip = 0.500)")
dec = metrics["decile_excess"]
kpi(c[2], f"{dec['10']:+.1%}", f"avg excess return of top-decile picks (all filings: {test['excess_ret'].mean():+.1%})")
spread = pd.Series(metrics["test_quarterly_spread"])
kpi(c[3], f"{(spread > 0).sum()} / {len(spread)}", "test quarters where top picks beat bottom picks")
st.write("")

tabs = st.tabs(["Live screener", "Company lookup", "What moves stocks", "Model scorecard", "How it works"])

# ============================================================================ 1. live screener
with tabs[0]:
    st.subheader("This quarter's filings, ranked by the model")
    st.markdown(
        f"<span class='muted'>Every S&P 500 company's latest filing whose 63-day outcome hasn't happened yet "
        f"(filed {live['filed'].min():%b %d} – {live['filed'].max():%b %d, %Y}). Higher score = more likely to beat SPY. "
        f"Use as a research shortlist, not a buy list.</span>",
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
                "rev_growth": st.column_config.NumberColumn("Rev growth", format="percent"),
                "mom_3m": st.column_config.NumberColumn("3-mo momentum", format="percent"),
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
        fig_style(fig, 480, "Average score by sector", "latest filings · 0.5 = no edge either way")
        fig.update_xaxes(title="")
        st.plotly_chart(fig, width="stretch")

    st.caption(
        f"How much to trust these scores: on 2023–26 filings the model never saw, the top 10% beat SPY "
        f"{metrics['test_threshold_table'][1]['precision (hit rate)']:.0%} of the time vs {BASE_RATE:.0%} for all filings. "
        "It's an edge, not a guarantee. Not investment advice."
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
                            colorbar=dict(title="score", thickness=10, len=0.6)),
                customdata=np.stack([pts["form"], pts["prob"], pts["excess_ret"].fillna(np.nan)], axis=1),
                hovertemplate="%{x|%b %d %Y} %{customdata[0]}<br>score %{customdata[1]:.3f}"
                              "<br>actual excess return %{customdata[2]:+.1%}<extra></extra>",
            ))
            fig_style(fig, 420, f"{tk} price, with each filing colored by the model's score",
                      "green = model expected it to beat SPY · hover a dot for the actual outcome")
            fig.update_layout(showlegend=False)
        else:
            fig_style(fig, 420, "Price data unavailable right now")
        st.plotly_chart(fig, width="stretch")

    with b:
        if latest is not None:
            st.markdown("<div class='eyebrow'>Try the model</div>", unsafe_allow_html=True)
            st.markdown(f"**Latest filing:** {latest['form']} filed {pd.Timestamp(latest['filed']):%b %d, %Y}. "
                        "Move the sliders to see how the score would change.")
            row = latest[NUMERIC + CATEGORICAL].to_frame().T.copy()
            for col_ in NUMERIC:
                row[col_] = pd.to_numeric(row[col_], errors="coerce")

            def slider(col_, lo, hi, step, fmt="%.2f"):
                v = row[col_].iloc[0]
                v = float(np.clip(v if pd.notna(v) else 0.0, lo, hi))
                row[col_] = st.slider(label(col_), lo, hi, v, step, format=fmt, key=f"{tk}-{col_}")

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
            st.caption(f"Ranks above {pct_rank:.0%} of this quarter's filings.")

    st.markdown("##### Latest Yahoo Finance headlines (scraped live)")
    news = headlines_for(tk.replace(".", "-"))
    if news.empty:
        st.caption("Couldn't reach Yahoo Finance right now.")
    else:
        tone = news["sentiment"].sum()
        st.caption(f"Keyword tone of the latest {len(news)} headlines: "
                   f"{'positive' if tone > 0 else 'negative' if tone < 0 else 'neutral'} ({tone:+d}). "
                   "Shown for context only: Yahoo keeps just ~20 recent headlines, so there's no history to train on.")
        for _, r in news.head(8).iterrows():
            dot = "🟢" if r["sentiment"] > 0 else "🔴" if r["sentiment"] < 0 else "⚪"
            when = pd.Timestamp(r["published"]).strftime("%b %d") if pd.notna(r.get("published")) else ""
            st.markdown(f"{dot} [{r['title']}]({r['link']}) <span class='muted'>{when}</span>", unsafe_allow_html=True)

# ============================================================================ 3. what moves stocks
with tabs[2]:
    st.subheader("What separates winners from losers?")
    yr = st.slider("Filing years", int(explore["filed_year"].min()), int(explore["filed_year"].max()), (2010, 2026))
    ex = explore[explore["filed_year"].between(*yr)]

    feats = [c for c in NUMERIC if c not in ("filed_month", "is_10k")]
    l, r = st.columns(2)
    with l:
        feat = st.selectbox("Feature", feats, index=feats.index("vol_3m"), format_func=label)
        q = quintile_returns(ex, feat)
        fig = go.Figure(go.Bar(x=q.index, y=q.values, marker_color=[style.UP if v > 0 else style.DOWN for v in q.values],
                               hovertemplate="%{x}: %{y:+.2%}<extra></extra>"))
        fig_style(fig, 400, f"Excess return by {label(feat).lower()} quintile",
                  "quintiles formed within each year · Q1 lowest, Q5 highest")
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
            colorbar=dict(title="avg excess", tickformat="+.0%", thickness=10),
            hovertemplate="x %{x:.0%}, y %{y:.0%}<br>avg excess %{z:+.2%}<extra></extra>",
        ))
        fig_style(fig, 400, "Return surface", "average excess return over the percentile grid of two features")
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
    fig_style(fig, 520, "Distribution of 63-day excess returns by sector", "clipped at ±60% · line = mean")
    fig.update_xaxes(tickformat="+.0%", title="")
    fig.update_yaxes(title="")
    st.plotly_chart(fig, width="stretch")
    st.info("**Takeaway:** the signal is weak and U-shaped. Small, volatile, fast-moving companies beat the "
            "steady middle more often, which is partly a risk premium and partly survivorship bias "
            "(today's S&P 500 is made of companies that won).")

# ============================================================================ 4. model scorecard
with tabs[3]:
    st.subheader("How well does it work on data it never saw?")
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
        fig_style(fig, 380, "Validation AUC, 2020–2022", f"5-fold time-series CV for tuning · selected: {best}")
        fig.update_xaxes(range=[0.48, max(0.55, vt["AUC"].max() + 0.01)])
        st.plotly_chart(fig, width="stretch")
    with r:
        d = pd.Series(metrics["decile_excess"]).astype(float)
        d.index = d.index.astype(int)
        fig = go.Figure(go.Bar(x=d.index, y=d.values, marker_color=[style.UP if v > 0 else style.DOWN for v in d.values],
                               hovertemplate="decile %{x}: %{y:+.2%}<extra></extra>"))
        fig.add_hline(y=test["excess_ret"].mean(), line_dash="dash", line_color=style.MUTED,
                      annotation_text="avg filing", annotation_position="bottom left")
        fig_style(fig, 380, "Test set 2023–26: excess return by model decile",
                  "1 = least likely to beat SPY · 10 = most likely")
        fig.update_yaxes(tickformat="+.1%")
        fig.update_xaxes(dtick=1)
        st.plotly_chart(fig, width="stretch")

    st.markdown("##### Choose how picky to be")
    top = st.slider("Act only on the model's top X% most confident filings", 1, 100, 10, format="%d%%")
    cut = np.quantile(test["prob"], 1 - top / 100)
    sel = test[test["prob"] >= cut]
    k = st.columns(4)
    kpi(k[0], f"{len(sel):,}", "filings selected")
    kpi(k[1], f"{sel[TARGET].mean():.1%}", f"precision: share that beat SPY (base rate {BASE_RATE:.0%})")
    kpi(k[2], f"{sel[TARGET].sum() / test[TARGET].sum():.1%}", "recall: share of all winners caught")
    kpi(k[3], f"{sel['excess_ret'].mean():+.2%}", "avg 63-day excess return")
    st.caption("Tighter threshold → higher precision, lower recall. A research team with limited time should be picky.")

    l, r = st.columns([1, 1.25])
    with l:
        cm = np.array(metrics["confusion_matrix"])
        fig = go.Figure(go.Heatmap(
            z=cm, x=["predicted lag", "predicted beat"], y=["actually lagged", "actually beat"],
            colorscale=[[0, "#eef1ff"], [1, style.ACCENT]], showscale=False,
            text=[[f"{v:,}<br>{v / cm.sum():.0%}" for v in row] for row in cm], texttemplate="%{text}",
            textfont=dict(size=15),
        ))
        fig_style(fig, 360, "Confusion matrix (test, threshold 0.5)",
                  f"accuracy {tm['accuracy']:.1%} vs {metrics['test'][next(iter(metrics['test']))]['accuracy']:.1%} baseline")
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_xaxes(showgrid=False)
        st.plotly_chart(fig, width="stretch")
    with r:
        imp = importance.head(10).iloc[::-1]
        fig = go.Figure(go.Bar(x=imp["importance"], y=imp["label"], orientation="h", marker_color=style.ACCENT,
                               error_x=dict(array=imp["std"], color=style.MUTED, thickness=1),
                               hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
        fig_style(fig, 360, "What the model relies on", "permutation importance: AUC lost when a feature is shuffled")
        st.plotly_chart(fig, width="stretch")

    sq = pd.Series(metrics["test_quarterly_spread"])
    fig = go.Figure(go.Bar(x=sq.index, y=sq.values, marker_color=[style.UP if v > 0 else style.DOWN for v in sq.values],
                           hovertemplate="%{x}: %{y:+.2%}<extra></extra>"))
    fig.add_hline(y=sq.mean(), line_dash="dash", line_color=style.ACCENT,
                  annotation_text=f"avg {sq.mean():+.1%}", annotation_position="top left")
    fig_style(fig, 320, "Is the edge consistent?", "each quarter: top-20% picks minus bottom-20% picks, excess return")
    fig.update_yaxes(tickformat="+.0%")
    st.plotly_chart(fig, width="stretch")

# ============================================================================ 5. how it works
with tabs[4]:
    st.subheader("Pipeline")
    steps = [
        ("1 · Scrape", "Wikipedia S&P 500 table → tickers, sectors, SEC IDs. SEC EDGAR XBRL → every 10-Q/10-K since 2009. Yahoo Finance → prices, splits, headlines."),
        ("2 · Clean & merge", "Dedupe share classes, drop late/odd filings, derive missing liabilities, rebuild as-traded prices from split history, join filings ⟷ prices on the filing date."),
        ("3 · Engineer", "30 features: growth, margins, accruals, leverage, buybacks, valuation, momentum, volatility, and each company vs. its own history."),
        ("4 · Model", "Constant baseline + logistic regression, KNN, decision tree, random forest, gradient boosting. 5-fold time-series CV for tuning."),
        ("5 · Test once", "Train 2010–19 · validate 2020–22 · test 2023–26, with purge gaps so no outcome window crosses a boundary."),
    ]
    cols = st.columns(len(steps))
    for col_, (h, t) in zip(cols, steps):
        col_.markdown(f"<div class='kpi' style='height:100%'><div style='font-weight:650;color:{style.ACCENT}'>{h}</div>"
                      f"<div class='muted' style='margin-top:6px'>{t}</div></div>", unsafe_allow_html=True)
    st.write("")
    l, r = st.columns(2)
    with l:
        st.markdown("##### The target")
        st.markdown(
            "For each filing: buy at the close of the first trading day **after** it's public, hold 63 trading days "
            "(~one quarter, until the next filing). **Label = 1 if that beat SPY over the same days.** "
            "Every feature uses only information available before the filing date."
        )
        st.markdown("##### Caveats we take seriously")
        st.markdown(
            "- **Survivorship bias:** the company list is today's S&P 500, so it's tilted toward companies that succeeded.\n"
            "- **Regime drift:** 54% of 2010–19 filings beat SPY, only 43% of 2023–26 filings did (mega-cap concentration).\n"
            "- **Weak signal:** the classes overlap heavily, so a good stock model is right slightly more often than chance, and consistently."
        )
    with r:
        st.markdown("##### Splits")
        sp = pd.DataFrame(metrics["splits"]).T
        sp["beat_rate"] = sp["beat_rate"].astype(float).map("{:.1%}".format)
        st.dataframe(sp.rename(columns={"rows": "Filings", "from": "From", "to": "To", "beat_rate": "Beat SPY"}),
                     width="stretch")
        st.markdown("##### Recommendation")
        st.success("Use the model as a **ranking screen each earnings season**: focus research on the top-ranked ~10% "
                   "of new filings, be skeptical of the bottom-ranked, and never act on one prediction alone.")
