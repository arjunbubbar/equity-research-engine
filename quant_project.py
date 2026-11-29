"""
Quantitative Portfolio Scoring & Backtest Engine
=================================================
Real-book build of TRADING_PROJECT.docx — Modules 1, 3, 4 (Module 1 now
matches the actual Saxo account, not the original hypothetical 10-name
plan). Universe = every name held or closed since 31-Mar-2026 (24 tickers).

CUT BY DESIGN (and why):
  - Module 2 (Apify + VADER sentiment pipeline)  -> adds scraping/API-key overhead
    for a signal that a 3-factor score can approximate well enough at this scale.
  - Module 4 Backtrader engine                   -> replaced with vectorized pandas;
    same signal logic, no simulation-engine dependency, runs in seconds.
  - Module 5 (Plotly Dash + Saxo OAuth paper trading) -> not needed to prove the
    research/scoring/backtest methodology works; adds infra, not insight.

WHAT'S REAL:
  - Live price + fundamentals pulls via yfinance (no placeholder data).
  - Honest metrics only: Sharpe, max drawdown, hit rate, alpha vs an equal-weighted
    basket of the full real universe (not Nasdaq — most holdings aren't pure tech).
  - No fabricated Sharpe/alpha numbers anywhere. If a metric can't be computed
    from real data, it's left out, not guessed.

RUN:
  pip install -r requirements.txt
  python quant_project.py
"""

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# ---------------------------------------------------------------------------
# 1. UNIVERSE — the real book: 15 currently held + 9 closed since 31-Mar-2026
# ---------------------------------------------------------------------------
CURRENTLY_HELD = ["NVDA", "TSM", "CRDO", "MSFT", "META", "GOOGL", "MU", "VRTX",
                   "LASR", "CCJ", "RKLB", "ONDS", "TMC", "OPRA", "HLIT"]
CLOSED_SINCE_MAR31 = ["LLY", "SNDK", "NBIS", "GE", "HOOD", "BE", "INTU", "PLTR", "NTR"]
TICKERS = CURRENTLY_HELD + CLOSED_SINCE_MAR31   # full 24-name real universe

# Status map, used to annotate the scorecard — closed names are watchlist-only
# (monitoring for re-entry), not live positions.
POSITION_STATUS = {t: "HELD" for t in CURRENTLY_HELD}
POSITION_STATUS.update({t: "CLOSED" for t in CLOSED_SINCE_MAR31})

BENCHMARK_LABEL = "Equal-Weighted 24-Name Real-Book Basket"
START = "2026-03-31"   # matches the real Saxo account's tracked performance
                        # window, so this backtest is directly comparable to
                        # the actual +43.38% "% Return in Period" result —
                        # not an arbitrary lookback.
END = datetime.today().strftime("%Y-%m-%d")

# ---------------------------------------------------------------------------
# 2. DATA PULL  (Module 1 Step 2 + Module 3 Step 1)
# ---------------------------------------------------------------------------
def pull_price_data(tickers, start, end):
    px = yf.download(tickers, start=start, end=end, auto_adjust=True)["Close"]
    return px.dropna(how="all")

def pull_vix(start, end):
    vix = yf.download("^VIX", start=start, end=end, auto_adjust=True)["Close"]
    if isinstance(vix, pd.DataFrame):   # some yfinance versions return a 1-col DataFrame here
        vix = vix.iloc[:, 0]
    return vix

def pull_fundamentals(tickers):
    """Latest snapshot fundamentals via yfinance .info (point-in-time, not historical)."""
    rows = []
    for t in tickers:
        info = yf.Ticker(t).info
        rows.append({
            "ticker": t,
            "ev_to_revenue": info.get("enterpriseToRevenue"),
            "revenue_growth": info.get("revenueGrowth"),
            "target_mean_price": info.get("targetMeanPrice"),
            "recommendation_mean": info.get("recommendationMean"),  # 1=Strong Buy .. 5=Sell
            "current_price": info.get("currentPrice"),
        })
    return pd.DataFrame(rows).set_index("ticker")

# ---------------------------------------------------------------------------
# 2b. SECTOR MAP — needed so "vs sector median" (Step 3 factors 2 & 5) compares
#    like-for-like instead of averaging biotech against drone companies.
#    Matches the groupings used in stock_pitches.md.
# ---------------------------------------------------------------------------
SECTOR_MAP = {
    "NVDA": "AI Infra/Cloud", "MSFT": "AI Infra/Cloud", "META": "AI Infra/Cloud",
    "GOOGL": "AI Infra/Cloud", "NBIS": "AI Infra/Cloud",
    "MU": "Memory Semis", "SNDK": "Memory Semis",
    "TSM": "Semis/Foundry", "CRDO": "Semis/Foundry",
    "LASR": "Photonics",
    "CCJ": "Materials/Energy", "NTR": "Materials/Energy",
    "RKLB": "Space/Defense", "GE": "Space/Defense", "ONDS": "Space/Defense", "TMC": "Space/Defense",
    "HOOD": "Fintech", "INTU": "Fintech",
    "PLTR": "AI Software/Defense-Tech",
    "VRTX": "Pharma/Healthcare", "LLY": "Pharma/Healthcare",
    "BE": "Energy/Infrastructure",
    "OPRA": "Other", "HLIT": "Other",
}
# Sectors with only one member (Photonics, AI Software/Defense-Tech,
# Energy/Infrastructure) get a neutral valuation/quality score below — there's
# no in-book peer to compare against. That's a stated data limitation, not a
# bug: flagging it beats silently comparing nLight's EV/Revenue to Palantir's.

# ---------------------------------------------------------------------------
# 3. FACTOR SCORING  (Module 1 Step 3 — full 5-factor model per the original
#    spec, now that the universe is real and sector-mapped)
# ---------------------------------------------------------------------------
def _rescale_0_10(series):
    s = series.astype(float)
    rng = s.max() - s.min()
    if rng == 0 or pd.isna(rng):
        # No spread among the real values -> neutral 5.0, not a divide-by-zero.
        # But entries that were NaN to begin with must STAY NaN here — found
        # via unit testing that the original version silently overwrote
        # genuine missing data with a fabricated 5.0 whenever the non-missing
        # values happened to be identical (e.g. a small sector group sharing
        # the same analyst rating), which is exactly the kind of "confident
        # score from no data" bug this project has already caught twice.
        out = pd.Series(5.0, index=s.index)
        out[s.isna()] = np.nan
        return out
    return 10 * (s - s.min()) / rng

def _vs_sector_median(series, sector_map, invert=False):
    """Score each name relative to its OWN sector's median, not the whole book.
    Robust to being called with any SUBSET of the full universe (e.g. in
    tests, or a future filtered watchlist) — filters sector_map down to
    series.index first, so it never tries to assign values for tickers that
    aren't actually present in the input series. Found via unit testing:
    the original version silently broke (KeyError) when called with fewer
    tickers than the full SECTOR_MAP, because pandas aligns a partial Series
    against a full-universe dict on their UNION of indices, not just the
    series' own index."""
    sector_series = pd.Series(sector_map).reindex(series.index)  # only known tickers
    df = pd.DataFrame({"value": series, "sector": sector_series})
    out = pd.Series(index=series.index, dtype=float)
    for sector, group in df.groupby("sector"):
        med = group["value"].median()
        if len(group) == 1 or med == 0 or pd.isna(med):
            out.loc[group.index] = 0.0   # single-member sector: neutral, no peer to compare
        else:
            rel = (med - group["value"]) / med if invert else (group["value"] - med) / med
            out.loc[group.index] = rel
    return out

# Factor 1: Momentum — price above 50-day MA
def score_momentum(price_df):
    ma50 = price_df.rolling(50).mean()
    pct_above = (price_df.iloc[-1] / ma50.iloc[-1] - 1).clip(-0.2, 0.2)
    return _rescale_0_10(pct_above)

# Factor 2: Fundamental quality — revenue growth vs sector median
def score_fundamental_quality(fund_df):
    rel = _vs_sector_median(fund_df["revenue_growth"], SECTOR_MAP, invert=False)
    return _rescale_0_10(rel)

# Factor 3: Analyst conviction — upside to target + recommendation strength
def score_analyst(fund_df):
    upside = (fund_df["target_mean_price"] / fund_df["current_price"] - 1)
    conviction = (6 - fund_df["recommendation_mean"]) / 5
    combined = 0.6 * upside.clip(-0.5, 0.5) + 0.4 * conviction
    return _rescale_0_10(combined)

# Factor 4: Sentiment alignment — NEUTRAL FALLBACK. Used if Module 2's live
# pipeline (sentiment_pipeline.py) isn't configured yet, or fails for any
# reason (missing Apify token, no internet, etc). Never fabricates a score.
def score_sentiment_stub(tickers):
    return pd.Series(5.0, index=tickers)

def get_sentiment_factor(tickers):
    """
    Tries Module 2's real, live sentiment pipeline first. Falls back to the
    neutral stub if it's not configured or errors out for any reason — a
    Module 2 hiccup should never crash the rest of the model.
    Returns (factor_series, sector_sentiment_raw: dict, is_real: bool).
    sector_sentiment_raw is the -1..+1 VADER scale (not the 0-10 rescaled
    factor) — needed separately for generate_signals()'s doc-spec
    thresholds (+0.2/-0.3), which only make sense on the raw scale.
    """
    try:
        import sentiment_pipeline as sp
        raw = sp.fetch_headlines()
        if raw.empty:
            print("  [sentiment] No headlines returned from Apify — using neutral fallback")
            return score_sentiment_stub(tickers), {}, False
        classified = sp.classify_dataframe(raw)
        scored = sp.score_sentiment(classified)
        sector_feed = sp.aggregate_sector_sentiment(scored)
        factor = sp.build_sentiment_factor(sector_feed, tickers, SECTOR_MAP)
        print(f"  [sentiment] Live feed loaded — {len(raw)} headlines, "
              f"{len(sector_feed)} sectors with signal")
        return factor, sector_feed, True
    except Exception as e:
        print(f"  [sentiment] Module 2 not available ({e}) — using neutral fallback")
        return score_sentiment_stub(tickers), {}, False

# Factor 5: Valuation — EV/Revenue vs sector median (cheaper = higher score)
def score_valuation(fund_df):
    rel = _vs_sector_median(fund_df["ev_to_revenue"], SECTOR_MAP, invert=True)
    return _rescale_0_10(rel)

def build_composite(price_df, fund_df):
    mom = score_momentum(price_df)
    qual = score_fundamental_quality(fund_df)
    an = score_analyst(fund_df)
    sent, sector_sentiment_raw, sentiment_is_real = get_sentiment_factor(fund_df.index)
    val = score_valuation(fund_df)
    factor_df = pd.DataFrame({
        "momentum": mom, "fundamental_quality": qual, "analyst": an,
        "sentiment": sent, "valuation": val,
    })
    # Average over whatever factors ARE available (e.g. HLIT/OPRA are only
    # missing analyst data) — but if 3+ of 5 factors are missing (e.g. TMC,
    # which yfinance has almost no fundamentals for), leave composite as NaN
    # rather than fabricate a confident-looking score from 1-2 data points.
    composite = factor_df.mean(axis=1, skipna=True)
    too_sparse = factor_df.isna().sum(axis=1) >= 3
    composite[too_sparse] = np.nan
    out = factor_df.copy()
    out["composite"] = composite
    out["status"] = out.index.map(POSITION_STATUS)
    out.attrs["sentiment_is_real"] = sentiment_is_real
    out.attrs["sector_sentiment_raw"] = sector_sentiment_raw
    return out.sort_values("composite", ascending=False)

# ---------------------------------------------------------------------------
# 3b. SECTOR PERFORMANCE ATTRIBUTION  (Module 1 Step 4 — rolling, time-series
#    version. This is distinct from sector_attribution.md, which covers the
#    REAL closed-trade P&L to date; this tracks ongoing sector performance
#    within the price-history window so it updates every time you rerun.)
# ---------------------------------------------------------------------------
def sector_returns_over_time(price_df, sector_map):
    """Equal-weighted cumulative return curve for each sector grouping."""
    rets = price_df.pct_change().dropna()
    sectors = pd.Series(sector_map)
    curves = {}
    for sector in sectors.unique():
        members = [m for m in sectors[sectors == sector].index if m in rets.columns]
        if not members:
            continue
        sector_ret = rets[members].mean(axis=1)
        curves[sector] = (1 + sector_ret).cumprod()
    return pd.DataFrame(curves)

def sector_map_counts(sectors):
    s = pd.Series(SECTOR_MAP)
    return {sec: (s == sec).sum() for sec in sectors}

def sector_attribution_summary(sector_curves, bench_curve):
    """Final return per sector vs the full-book benchmark, ranked."""
    bench_total = bench_curve.iloc[-1] - 1
    summary = pd.DataFrame({"sector_return": sector_curves.iloc[-1] - 1})
    summary["vs_benchmark"] = summary["sector_return"] - bench_total
    summary["member_count"] = pd.Series(sector_map_counts(sector_curves.columns))
    return summary.sort_values("sector_return", ascending=False)

def plot_sector_attribution(sector_curves, bench_curve, path="sector_attribution.png"):
    plt.figure(figsize=(10, 6))
    for col in sector_curves.columns:
        plt.plot(sector_curves.index, sector_curves[col], label=col, linewidth=1.5)
    plt.plot(bench_curve.index, bench_curve, label="Full 24-Name Benchmark",
              color="black", linewidth=2.5, linestyle="--")
    plt.legend(fontsize=8, loc="upper left", ncol=2)
    plt.title("Sector Performance Attribution Over Time — Rolling (Module 1, Step 4)")
    plt.ylabel("Growth of £1")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

# ---------------------------------------------------------------------------
# 4. REGIME DETECTOR  (Module 3 Steps 2-4)
# ---------------------------------------------------------------------------

# Step 2: Geopolitical intensity score — counts 'escalation'-classified
# headlines from Module 2, normalized to 0-10. This was cut in the earlier
# reduced-scope version since it depended on Module 2, which is now built.
def get_geopolitical_intensity():
    """
    Returns (intensity: float 0-10, is_real: bool). Falls back to 0 (no
    detected escalation signal) if Module 2 isn't configured or errors —
    same honest-fallback pattern used for the sentiment factor.
    """
    try:
        import sentiment_pipeline as sp
        raw = sp.fetch_headlines()
        if raw.empty:
            return 0.0, False
        classified = sp.classify_dataframe(raw)
        escalation_count = (classified["event_type"] == "escalation").sum()
        intensity = min(float(escalation_count), 10.0)
        return intensity, True
    except Exception as e:
        print(f"  [regime] Geopolitical intensity unavailable ({e}) — treating as 0")
        return 0.0, False

# Step 3-4, VIX-ONLY version — kept separate because Module 2 only gives a
# CURRENT headline snapshot, not a historical time series. This version is
# what module3_historical_validation.py uses to backtest against 2022/2026,
# since there's no way to get 2022 headline data retroactively.
def classify_regime(vix_series):
    def label(v):
        if v > 30: return "Crisis"
        if v >= 20: return "Elevated"
        return "Normal"
    regime = vix_series.apply(label)
    mult = regime.map({"Normal": 1.0, "Elevated": 0.7, "Crisis": 0.5})
    return regime, mult

# Step 3-4, FULL version — combines VIX with the live geopolitical intensity
# score, per the original doc spec exactly: "Normal: VIX below 20 and
# intensity low. Elevated: VIX 20-30 or intensity medium. Crisis: VIX above
# 30 or intensity high." Intensity thresholds (low<3, medium 3-6, high>6)
# are a design choice — the doc specifies "normalize 0-10" but not exact
# cutoffs, so this is stated explicitly rather than left implicit.
# NOTE: intensity is a single CURRENT value applied uniformly across the
# whole vix_series (same point-in-time limitation as the sentiment factor —
# see backtest_honesty_notes.md). Fine for live/current regime reads, not
# valid for historical backtesting.
def classify_regime_live(vix_series, intensity=0.0):
    def label(v):
        if v > 30 or intensity > 6:
            return "Crisis"
        if v >= 20 or 3 <= intensity <= 6:
            return "Elevated"
        return "Normal"
    regime = vix_series.apply(label)
    mult = regime.map({"Normal": 1.0, "Elevated": 0.7, "Crisis": 0.5})
    return regime, mult

# ---------------------------------------------------------------------------
# 5. SIGNAL GENERATION  (Module 4 Step 1 — the doc's literal signal rules,
#    not the earlier top-N-by-composite simplification)
# ---------------------------------------------------------------------------
def generate_signals(price_df, scores, sector_sentiment_raw, regime):
    """
    Doc-spec signal rules, evaluated at the most recent date (a live
    "would I enter this now" snapshot, not a day-by-day walk-forward —
    see backtest_honesty_notes.md for why a true daily walk-forward isn't
    built with current data access):
      LONG:  composite > 7  AND  sector sentiment > +0.2  AND
             price > 50-day MA  AND  regime != Crisis
      AVOID: composite < 4  OR  sector sentiment < -0.3  OR  regime == Crisis
      (everything else: Neutral)
    Uses RAW -1..+1 sector sentiment, not the 0-10 rescaled composite
    factor — the doc's +0.2/-0.3 thresholds only make sense on that scale.
    """
    ma50 = price_df.rolling(50).mean().iloc[-1]
    latest_price = price_df.iloc[-1]
    above_ma = (latest_price > ma50)

    current_regime = regime.iloc[-1]
    regime_is_crisis = (current_regime == "Crisis")

    sig = pd.DataFrame(index=scores.index)
    sig["composite"] = scores["composite"]
    sig["status"] = scores["status"]
    sig["sector"] = sig.index.map(SECTOR_MAP)
    sig["sector_sentiment_raw"] = sig["sector"].map(sector_sentiment_raw).fillna(0.0)
    sig["above_50ma"] = above_ma.reindex(sig.index)
    sig["regime"] = current_regime

    long_mask = (
        (sig["composite"] > 7) &
        (sig["sector_sentiment_raw"] > 0.2) &
        (sig["above_50ma"] == True) &
        (not regime_is_crisis)
    )
    avoid_mask = (
        (sig["composite"] < 4) |
        (sig["sector_sentiment_raw"] < -0.3) |
        regime_is_crisis
    )
    sig["signal"] = "Neutral"
    sig.loc[avoid_mask, "signal"] = "Avoid"
    sig.loc[long_mask, "signal"] = "Long"   # Long overrides Avoid if somehow both trip
    return sig.sort_values("composite", ascending=False)

# ---------------------------------------------------------------------------
# 6. VECTORIZED BACKTEST  (Module 4 Steps 1, 4-5 — Backtrader replaced w/ pandas)
# ---------------------------------------------------------------------------
COMMISSION_PER_TRADE = 0.001  # 0.1% per trade — matches the original doc's
                               # Backtrader commission spec, previously
                               # dropped when Backtrader was replaced with
                               # a vectorized backtest. Restored here rather
                               # than left as a silent frictionless-trading
                               # assumption.

def run_backtest(price_df, scores, regime_mult, signals=None, top_n=5,
                  tradeable_only=True, apply_transaction_costs=True):
    """
    If `signals` (from generate_signals) is provided, the long book is every
    HELD name actually flagged "Long" by the doc's real signal rule — not a
    top-N heuristic. Composite>7 AND sentiment>+0.2 AND above-50MA AND
    non-Crisis is a genuinely strict combination; if NOTHING qualifies this
    run, that's reported honestly and the function falls back to top-N so
    the backtest still produces a comparison rather than an empty portfolio.

    apply_transaction_costs=True (default) charges COMMISSION_PER_TRADE at
    both entry and exit (a single round-trip, since this backtest holds a
    static position for the whole window rather than rebalancing daily).
    Set False to see the frictionless (unrealistic) comparison. NOTE: a real
    rebalancing strategy would pay this cost far more often than a static
    buy-and-hold does — this models ONE round-trip, not ongoing turnover,
    which is a real, stated limitation, not a claim of full cost realism.
    """
    rets = price_df.pct_change().dropna()
    used_real_signals = False

    if signals is not None:
        candidates = signals[signals["signal"] == "Long"]
        if tradeable_only:
            candidates = candidates[candidates["status"] == "HELD"]
        long_names = candidates.index.tolist()
        if long_names:
            used_real_signals = True
        else:
            print("  [backtest] Zero names met the Long signal criteria this run — "
                  "falling back to top-5 composite so there's still a comparison to show")
            fallback = scores[scores["status"] == "HELD"] if tradeable_only else scores
            long_names = fallback.head(top_n).index.tolist()
    else:
        candidates = scores[scores["status"] == "HELD"] if tradeable_only else scores
        long_names = candidates.head(top_n).index.tolist()

    strat_rets = rets[long_names].mean(axis=1)
    strat_rets = strat_rets * regime_mult.reindex(strat_rets.index).ffill().fillna(1.0)

    total_cost_pct = 0.0
    if apply_transaction_costs and len(strat_rets) > 0:
        strat_rets = strat_rets.copy()
        strat_rets.iloc[0] -= COMMISSION_PER_TRADE    # entry cost
        strat_rets.iloc[-1] -= COMMISSION_PER_TRADE   # exit cost (assumes closed at window end)
        total_cost_pct = COMMISSION_PER_TRADE * 2

    bench_rets = rets[price_df.columns].mean(axis=1)  # equal-weighted 24-name basket

    strat_curve = (1 + strat_rets).cumprod()
    bench_curve = (1 + bench_rets).cumprod()

    up_days = strat_rets[strat_rets > 0]
    down_days = strat_rets[strat_rets < 0]

    stats = {
        "strategy_total_return": strat_curve.iloc[-1] - 1,
        "benchmark_total_return": bench_curve.iloc[-1] - 1,
        "alpha_vs_basket": (strat_curve.iloc[-1] - 1) - (bench_curve.iloc[-1] - 1),
        "strategy_sharpe": _sharpe(strat_rets),
        "benchmark_sharpe": _sharpe(bench_rets),
        "strategy_max_drawdown": _max_drawdown(strat_curve),
        "benchmark_max_drawdown": _max_drawdown(bench_curve),
        "hit_rate": (strat_rets > 0).mean(),
        "avg_up_day": up_days.mean() if len(up_days) else 0.0,
        "avg_down_day": down_days.mean() if len(down_days) else 0.0,
        "transaction_cost_pct": total_cost_pct,
    }
    stats["used_real_signals"] = used_real_signals
    stats["long_book"] = long_names
    return strat_curve, bench_curve, stats

def _sharpe(rets, rf=0.0, periods=252):
    excess = rets - rf / periods
    return np.sqrt(periods) * excess.mean() / excess.std()

def _max_drawdown(curve):
    peak = curve.cummax()
    return ((curve - peak) / peak).min()

# ---------------------------------------------------------------------------
# 6. OUTPUT  (Module 1 Step 5 scorecard heatmap, Module 4 Step 4 equity curve)
# ---------------------------------------------------------------------------
def plot_scorecard(scores, path="scorecard.png"):
    labels = [f"{t} ({s})" for t, s in zip(scores.index, scores["status"])]
    factor_cols = ["momentum", "fundamental_quality", "analyst", "sentiment", "valuation", "composite"]
    sentiment_is_real = scores.attrs.get("sentiment_is_real", False)
    subtitle = ("(sentiment is LIVE data from Module 2)" if sentiment_is_real
                else "(sentiment is a neutral fallback — Module 2 unavailable this run)")
    plt.figure(figsize=(7, 11))
    sns.heatmap(scores[factor_cols].set_axis(labels),
                annot=True, cmap="RdYlGn", vmin=0, vmax=10, fmt=".1f")
    plt.title(f"5-Factor Scorecard — Real 24-Name Book (Held + Closed since 31-Mar)\n{subtitle}")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

def plot_equity_curve(strat_curve, bench_curve, used_real_signals=False, path="equity_curve.png"):
    plt.figure(figsize=(9, 5))
    label = "Signal Strategy (Long-flagged names)" if used_real_signals else "Signal Strategy (Top-5 Composite fallback)"
    plt.plot(strat_curve, label=label)
    plt.plot(bench_curve, label=BENCHMARK_LABEL)
    plt.legend()
    plt.title("Strategy vs Equal-Weighted Basket")
    plt.ylabel("Growth of £1")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

# ---------------------------------------------------------------------------
# 7. MAIN
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Pulling price history...")
    prices = pull_price_data(TICKERS, START, END)

    print("Pulling VIX...")
    vix = pull_vix(START, END)

    # Backtest sizing MUST use VIX-only historical regime, not today's live
    # intensity applied retroactively — see backtest_honesty_notes.md.
    # Smearing a single current-moment intensity reading across 3 months of
    # history would be look-ahead bias, the same category of mistake as the
    # fundamentals factor's issue, just in the regime detector this time.
    regime, mult = classify_regime(vix)

    print("Computing geopolitical intensity (Module 3 Step 2)...")
    intensity, intensity_is_real = get_geopolitical_intensity()
    today_regime, today_mult = classify_regime_live(vix.tail(1), intensity)
    print(f"  Current intensity: {intensity:.1f}/10 "
          f"({'live from Module 2' if intensity_is_real else 'no signal / Module 2 unavailable'})")
    print(f"  TODAY's live regime: {today_regime.iloc[-1]} "
          f"(sizing multiplier: {today_mult.iloc[-1]:.0%}) — "
          f"informational only, NOT applied to the historical backtest below")
    print(f"  Backtest's historical regime (VIX-only, no look-ahead): "
          f"{regime.iloc[-1]} as of the most recent date in the window")

    print("Pulling fundamentals snapshot...")
    fundamentals = pull_fundamentals(TICKERS)

    print("Scoring...")
    scores = build_composite(prices, fundamentals)
    print(scores.round(2))

    print("Generating signals (Module 4 Step 1)...")
    sector_sentiment_raw = scores.attrs.get("sector_sentiment_raw", {})
    signals = generate_signals(prices, scores, sector_sentiment_raw, regime)
    n_long = (signals["signal"] == "Long").sum()
    n_avoid = (signals["signal"] == "Avoid").sum()
    print(f"  {n_long} Long, {n_avoid} Avoid, {len(signals) - n_long - n_avoid} Neutral")
    if n_long > 0:
        print(signals[signals["signal"] == "Long"][["composite", "sector_sentiment_raw", "above_50ma", "signal"]])

    print("Backtesting...")
    strat_curve, bench_curve, stats = run_backtest(prices, scores, mult, signals=signals)
    print(f"  Long book used: {'real Long signals' if stats['used_real_signals'] else 'top-5 composite fallback'}")

    print("\n--- HONEST PERFORMANCE METRICS ---")
    skip_keys = {"used_real_signals", "long_book"}   # printed separately above, not numeric metrics
    for k, v in stats.items():
        if k in skip_keys:
            continue
        pct_keys = ("return", "alpha", "drawdown", "hit_rate", "avg_up_day", "avg_down_day", "transaction_cost")
        print(f"{k}: {v:.2%}" if any(p in k for p in pct_keys) else f"{k}: {v:.2f}")

    print("\nComputing sector attribution...")
    sector_curves = sector_returns_over_time(prices, SECTOR_MAP)
    sector_summary = sector_attribution_summary(sector_curves, bench_curve)
    print("\n--- SECTOR PERFORMANCE ATTRIBUTION (rolling, this backtest window) ---")
    display_summary = sector_summary.copy()
    display_summary["sector_return"] = display_summary["sector_return"].apply(lambda x: f"{x:.2%}")
    display_summary["vs_benchmark"] = display_summary["vs_benchmark"].apply(lambda x: f"{x:.2%}")
    print(display_summary)

    plot_scorecard(scores)
    plot_equity_curve(strat_curve, bench_curve, used_real_signals=stats["used_real_signals"])
    plot_sector_attribution(sector_curves, bench_curve)
    print("\nSaved scorecard.png, equity_curve.png, and sector_attribution.png")
