"""
Module 5, Steps 1-3 — Live Dashboard
======================================
Plotly Dash app with the 5 panels the doc specifies:
  1. Portfolio scorecard heatmap (Module 1)
  2. Sector sentiment feed (Module 2)
  3. Active signals with plain-English reasoning (Module 4)
  4. Regime indicator — VIX + geopolitical intensity (Module 3)
  5. Sector performance attribution (Module 1 Step 4, rolling version)

Pulls live data from quant_project.py and sentiment_pipeline.py when you
click Refresh. True 15-min auto-refresh (as in the original doc spec) would
need a background scheduler (e.g. dcc.Interval) — a manual refresh button
is the practical version for a local research dashboard you run on demand;
swapping in dcc.Interval(interval=15*60*1000) is a one-line change if you
want the auto-refresh later.

RUN:
  python dashboard.py
Then open http://127.0.0.1:8050 in your browser.
"""
import dash
from dash import dcc, html, Input, Output
import plotly.graph_objects as go
import pandas as pd

import quant_project as qp


def load_all_data():
    """One function that runs the whole live pipeline and returns everything
    the dashboard's 5 panels need — this is genuinely the same pipeline as
    quant_project.py's __main__ block, just returning data instead of
    printing it, so the dashboard and the CLI script never drift apart."""
    prices = qp.pull_price_data(qp.TICKERS, qp.START, qp.END)
    vix = qp.pull_vix(qp.START, qp.END)

    # Historical regime (VIX-only, no look-ahead) drives the backtest/sector
    # attribution below. Today's live regime (VIX + intensity) is separate,
    # informational — same split as quant_project.py's main block, see
    # backtest_honesty_notes.md for why these must stay separate.
    regime, mult = qp.classify_regime(vix)
    intensity, intensity_is_real = qp.get_geopolitical_intensity()
    today_regime, today_mult = qp.classify_regime_live(vix.tail(1), intensity)

    fundamentals = qp.pull_fundamentals(qp.TICKERS)
    scores = qp.build_composite(prices, fundamentals)
    sector_sentiment_raw = scores.attrs.get("sector_sentiment_raw", {})
    sentiment_is_real = scores.attrs.get("sentiment_is_real", False)

    signals = qp.generate_signals(prices, scores, sector_sentiment_raw, regime)

    sector_curves = qp.sector_returns_over_time(prices, qp.SECTOR_MAP)
    strat_curve, bench_curve, stats = qp.run_backtest(prices, scores, mult, signals=signals)
    sector_summary = qp.sector_attribution_summary(sector_curves, bench_curve)

    return {
        "scores": scores, "signals": signals,
        "sector_sentiment_raw": sector_sentiment_raw, "sentiment_is_real": sentiment_is_real,
        "vix": vix, "intensity": intensity, "intensity_is_real": intensity_is_real,
        "today_regime": today_regime.iloc[-1], "today_mult": today_mult.iloc[-1],
        "sector_curves": sector_curves, "bench_curve": bench_curve,
        "sector_summary": sector_summary, "stats": stats,
    }


# ---------------------------------------------------------------------------
# PANEL 1: Portfolio scorecard heatmap (Module 1)
# ---------------------------------------------------------------------------
def build_scorecard_figure(scores):
    factor_cols = ["momentum", "fundamental_quality", "analyst", "sentiment", "valuation", "composite"]
    labels = [f"{t} ({s})" for t, s in zip(scores.index, scores["status"])]
    fig = go.Figure(data=go.Heatmap(
        z=scores[factor_cols].values, x=factor_cols, y=labels,
        colorscale="RdYlGn", zmin=0, zmax=10,
        text=scores[factor_cols].round(1).values, texttemplate="%{text}", textfont={"size": 10},
    ))
    fig.update_layout(title="Panel 1 — 5-Factor Scorecard (Held + Closed since 31-Mar)", height=750)
    return fig


# ---------------------------------------------------------------------------
# PANEL 2: Sector sentiment feed (Module 2)
# ---------------------------------------------------------------------------
def build_sentiment_figure(sector_sentiment_raw, is_real):
    if not sector_sentiment_raw:
        fig = go.Figure()
        fig.update_layout(title="Panel 2 — Sector Sentiment Feed (no signal this run)")
        return fig
    sectors = list(sector_sentiment_raw.keys())
    values = list(sector_sentiment_raw.values())
    colors = ["#2ca02c" if v > 0 else "#d62728" for v in values]
    fig = go.Figure(data=go.Bar(x=sectors, y=values, marker_color=colors))
    subtitle = "LIVE from Module 2" if is_real else "Module 2 unavailable this run"
    fig.update_layout(title=f"Panel 2 — Sector Sentiment Feed ({subtitle})",
                       yaxis_range=[-1, 1], yaxis_title="VADER compound (-1 to +1)")
    return fig


# ---------------------------------------------------------------------------
# PANEL 3: Active signals, plain-English reasoning (Module 4)
# ---------------------------------------------------------------------------
def build_signals_reasoning(signals):
    lines = []
    for ticker, row in signals.iterrows():
        if row["signal"] == "Neutral":
            continue
        reasoning = (f"{ticker}: {row['signal']}. Composite {row['composite']:.1f}, "
                     f"sentiment {row['sector_sentiment_raw']:+.2f}, "
                     f"{'above' if row['above_50ma'] else 'below'} 50MA, regime {row['regime']}")
        lines.append(reasoning)
    if not lines:
        lines = ["No Long/Avoid signals this run — every name is Neutral "
                 "(the Long rule requires all four conditions at once, "
                 "so this is common, not a bug)"]
    return lines


# ---------------------------------------------------------------------------
# PANEL 4: Regime indicator — VIX + geopolitical intensity (Module 3)
# ---------------------------------------------------------------------------
def build_regime_figure(vix, intensity, today_regime, today_mult, intensity_is_real):
    intensity_label = f"{intensity:.1f}/10" + ("" if intensity_is_real else " (no signal)")
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(float(vix.iloc[-1]), 1),
        title={"text": f"Panel 4 — VIX | Live regime: {today_regime} "
                        f"({today_mult:.0%} sizing) | Intensity: {intensity_label}"},
        gauge={"axis": {"range": [0, 50]},
               "steps": [{"range": [0, 20], "color": "#d4f4d4"},
                         {"range": [20, 30], "color": "#ffe4b5"},
                         {"range": [30, 50], "color": "#ffb3b3"}],
               "bar": {"color": "black"}},
    ))
    fig.update_layout(height=350)
    return fig


# ---------------------------------------------------------------------------
# PANEL 5: Sector performance attribution (Module 1 Step 4, rolling)
# ---------------------------------------------------------------------------
def build_sector_attribution_figure(sector_curves, bench_curve):
    fig = go.Figure()
    for col in sector_curves.columns:
        fig.add_trace(go.Scatter(x=sector_curves.index, y=sector_curves[col], name=col, line=dict(width=1.5)))
    fig.add_trace(go.Scatter(x=bench_curve.index, y=bench_curve, name="Full 24-Name Benchmark",
                              line=dict(color="black", width=3, dash="dash")))
    fig.update_layout(title="Panel 5 — Sector Performance Attribution (rolling)",
                       yaxis_title="Growth of £1", height=450)
    return fig


# ---------------------------------------------------------------------------
# DASH APP LAYOUT
# ---------------------------------------------------------------------------
app = dash.Dash(__name__)
app.title = "Quant Portfolio Dashboard"

app.layout = html.Div([
    html.H1("Personal Investment Portfolio — Live Dashboard"),
    html.P("Real 24-name book (15 held + 9 closed since 31-Mar-2026). "
           "Click Refresh to pull fresh yfinance/Apify data."),
    html.Button("Refresh Data", id="refresh-btn", n_clicks=0,
                style={"fontSize": 16, "padding": "8px 16px"}),
    html.Div(id="status-text", style={"marginTop": 10, "marginBottom": 20, "fontStyle": "italic"}),

    dcc.Graph(id="regime-fig"),

    html.Div([
        html.Div([dcc.Graph(id="scorecard-fig")], style={"width": "58%", "display": "inline-block", "verticalAlign": "top"}),
        html.Div([dcc.Graph(id="sentiment-fig")], style={"width": "40%", "display": "inline-block", "verticalAlign": "top"}),
    ]),

    html.H3("Panel 3 — Active Signals"),
    html.Ul(id="signals-list"),

    dcc.Graph(id="sector-attr-fig"),

    html.H4("Backtest snapshot (same window as the live account, 31-Mar → now)"),
    html.Div(id="stats-text"),
])


@app.callback(
    [Output("scorecard-fig", "figure"), Output("sentiment-fig", "figure"),
     Output("regime-fig", "figure"), Output("signals-list", "children"),
     Output("sector-attr-fig", "figure"), Output("status-text", "children"),
     Output("stats-text", "children")],
    [Input("refresh-btn", "n_clicks")],
)
def refresh_dashboard(n_clicks):
    if n_clicks == 0:
        # Don't hit yfinance/Apify on initial page load — wait for an explicit click
        empty = go.Figure()
        empty.update_layout(title="Click 'Refresh Data' to load")
        return empty, empty, empty, [html.Li("Click Refresh to load signals")], empty, "Not yet loaded", ""

    data = load_all_data()
    scorecard_fig = build_scorecard_figure(data["scores"])
    sentiment_fig = build_sentiment_figure(data["sector_sentiment_raw"], data["sentiment_is_real"])
    regime_fig = build_regime_figure(data["vix"], data["intensity"], data["today_regime"],
                                      data["today_mult"], data["intensity_is_real"])
    signals_list = [html.Li(line) for line in build_signals_reasoning(data["signals"])]
    sector_attr_fig = build_sector_attribution_figure(data["sector_curves"], data["bench_curve"])
    status = f"Last refreshed: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}"

    s = data["stats"]
    stats_text = (f"Strategy: {s['strategy_total_return']:+.1%} | "
                   f"Benchmark: {s['benchmark_total_return']:+.1%} | "
                   f"Alpha: {s['alpha_vs_basket']:+.1%} | "
                   f"Sharpe: {s['strategy_sharpe']:.2f} | "
                   f"Long book used: {'real signals' if s['used_real_signals'] else 'top-5 fallback'}")

    return scorecard_fig, sentiment_fig, regime_fig, signals_list, sector_attr_fig, status, stats_text


if __name__ == "__main__":
    app.run(debug=True)
