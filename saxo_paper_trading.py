"""
Module 5, Steps 4-5 — Saxo OpenAPI Paper Trading & Trade Logging
====================================================================
Submits a paper (simulation) order for every real "Long" signal from
Module 4, and logs it: timestamp, ticker, signal reasoning, entry price,
regime at time of trade — exactly what the doc specifies.

PRACTICAL SIMPLIFICATION (stated honestly, not hidden): Saxo's full OAuth
is an interactive authorization-code flow needing a browser redirect and a
running web server to catch the callback — real overhead for a personal
research tool. Saxo's developer portal has a simpler option: generate a
24-hour access token directly from your app's page in the SIM environment.
That's what this script uses. A production system would implement full
OAuth token refresh instead of manually regenerating every 24h — a
legitimate "what I'd build next" answer if asked.

SETUP REQUIRED FROM YOU (can't be done from this environment):
  1. Register at developer.saxobank.com (free)
  2. Create an app in the SIM (simulation) environment
  3. On the app's page, generate a 24-hour access token
  4. Find your SIM account key: Saxo dashboard -> Accounts
  5. Paste both into the CONFIG block below

RUN:
  python saxo_paper_trading.py
"""
import os
import requests
import pandas as pd
from datetime import datetime, timezone

import quant_project as qp

# ---------------------------------------------------------------------------
# CONFIG — fill these in with your own Saxo SIM credentials
# ---------------------------------------------------------------------------
SAXO_ACCESS_TOKEN = os.environ.get("SAXO_ACCESS_TOKEN", "YOUR_24H_SIM_TOKEN_HERE")
SAXO_ACCOUNT_KEY = os.environ.get("SAXO_ACCOUNT_KEY", "YOUR_SIM_ACCOUNT_KEY_HERE")
SAXO_BASE_URL = "https://gateway.saxobank.com/sim/openapi"
TRADE_LOG_PATH = "paper_trade_log.csv"


def _check_config():
    if SAXO_ACCESS_TOKEN == "YOUR_24H_SIM_TOKEN_HERE" or SAXO_ACCOUNT_KEY == "YOUR_SIM_ACCOUNT_KEY_HERE":
        raise RuntimeError(
            "Set SAXO_ACCESS_TOKEN and SAXO_ACCOUNT_KEY before running this — "
            "see the setup notes at the top of this file, or MODULE_5_SETUP.md."
        )


def lookup_uic(ticker):
    """Saxo identifies instruments by UIC (Universal Instrument Code), not
    ticker — look it up live rather than hardcoding, since UICs can differ
    between the SIM and live environments."""
    url = f"{SAXO_BASE_URL}/ref/v1/instruments"
    headers = {"Authorization": f"Bearer {SAXO_ACCESS_TOKEN}"}
    params = {"Keywords": ticker, "AssetTypes": "Stock"}
    r = requests.get(url, headers=headers, params=params, timeout=15)
    r.raise_for_status()
    results = r.json().get("Data", [])
    return results[0]["Identifier"] if results else None


def submit_paper_order(ticker, quantity=1):
    uic = lookup_uic(ticker)
    if uic is None:
        print(f"  [saxo] Could not find a UIC for {ticker} — skipping")
        return None
    url = f"{SAXO_BASE_URL}/trade/v2/orders"
    headers = {"Authorization": f"Bearer {SAXO_ACCESS_TOKEN}", "Content-Type": "application/json"}
    payload = {
        "AccountKey": SAXO_ACCOUNT_KEY,
        "Uic": uic,
        "AssetType": "Stock",
        "Amount": quantity,
        "OrderType": "Market",
        "BuySell": "Buy",
        "ManualOrder": False,   # required by Saxo's current API — this is an
                                 # algo-generated order, not manually placed
        "OrderDuration": {"DurationType": "DayOrder"},
    }
    r = requests.post(url, headers=headers, json=payload, timeout=15)
    if r.status_code not in (200, 201):
        print(f"  [saxo] Order failed for {ticker}: {r.status_code} {r.text[:200]}")
        return None
    print(f"  [saxo] Paper order submitted: {ticker} x{quantity}")
    return r.json()


def log_trade(ticker, reasoning, entry_price, regime_at_trade, order_response):
    """Doc spec: timestamp, ticker, signal reasoning, entry price, regime at
    time of trade, exit price, P/L. Exit price/P/L start as None — filling
    those in needs a separate exit-monitoring run (see close_position below),
    since a single script execution can't know the future."""
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "ticker": ticker,
        "signal_reasoning": reasoning,
        "entry_price": entry_price,
        "regime_at_trade": regime_at_trade,
        "order_id": order_response.get("OrderId") if order_response else None,
        "exit_price": None,
        "pnl": None,
    }
    try:
        log_df = pd.read_csv(TRADE_LOG_PATH)
        log_df = pd.concat([log_df, pd.DataFrame([row])], ignore_index=True)
    except FileNotFoundError:
        log_df = pd.DataFrame([row])
    log_df.to_csv(TRADE_LOG_PATH, index=False)
    print(f"  [saxo] Logged trade for {ticker} -> {TRADE_LOG_PATH}")


def close_position(ticker, exit_price):
    """Fills in exit_price/pnl for the most recent open (exit_price=NaN) log
    row for this ticker. Run this manually when you decide to exit a paper
    position — there's no automated exit-signal logic built here, matching
    the fact that Module 4's rules only define entry (Long/Avoid), not exit."""
    try:
        log_df = pd.read_csv(TRADE_LOG_PATH)
    except FileNotFoundError:
        print("  [saxo] No trade log found yet")
        return
    open_mask = (log_df["ticker"] == ticker) & (log_df["exit_price"].isna())
    if not open_mask.any():
        print(f"  [saxo] No open logged position found for {ticker}")
        return
    idx = log_df[open_mask].index[-1]
    entry = log_df.loc[idx, "entry_price"]
    log_df.loc[idx, "exit_price"] = exit_price
    log_df.loc[idx, "pnl"] = exit_price - entry
    log_df.to_csv(TRADE_LOG_PATH, index=False)
    print(f"  [saxo] Closed {ticker}: entry {entry:.2f} -> exit {exit_price:.2f}, "
          f"P/L {exit_price - entry:+.2f}")


def run_paper_trading_from_signals(signals_df, prices_df, regime_today):
    long_signals = signals_df[signals_df["signal"] == "Long"]
    if long_signals.empty:
        print("  [saxo] No Long signals this run — nothing to trade")
        return

    for ticker, row in long_signals.iterrows():
        entry_price = prices_df[ticker].iloc[-1]
        reasoning = (f"{ticker}: Long. Composite {row['composite']:.1f}, "
                     f"sector sentiment {row['sector_sentiment_raw']:+.2f}, "
                     f"{'above' if row['above_50ma'] else 'below'} 50MA, regime {regime_today}")
        print(f"  [saxo] {reasoning}")
        response = submit_paper_order(ticker)
        log_trade(ticker, reasoning, entry_price, regime_today, response)


if __name__ == "__main__":
    _check_config()

    print("Pulling latest data to check for Long signals...")
    prices = qp.pull_price_data(qp.TICKERS, qp.START, qp.END)
    vix = qp.pull_vix(qp.START, qp.END)
    regime, mult = qp.classify_regime(vix)
    fundamentals = qp.pull_fundamentals(qp.TICKERS)
    scores = qp.build_composite(prices, fundamentals)
    sector_sentiment_raw = scores.attrs.get("sector_sentiment_raw", {})
    signals = qp.generate_signals(prices, scores, sector_sentiment_raw, regime)

    n_long = (signals["signal"] == "Long").sum()
    print(f"  {n_long} Long signal(s) found this run")

    run_paper_trading_from_signals(signals, prices, regime.iloc[-1])
    print(f"\nDone. Check {TRADE_LOG_PATH} for the trade log.")
