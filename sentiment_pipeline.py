"""
Module 2 — News Sentiment Pipeline
===================================
Apify (RSS Feed Aggregator actor) -> classify by sector/event-type/region ->
VADER sentiment -> aggregate into a per-sector score that plugs directly
into quant_project.py's SECTOR_MAP, replacing the neutral placeholder.

SETUP REQUIRED FROM YOU (can't be done from this environment):
  1. Create a free Apify account at apify.com — done
  2. Run the "RSS Feed Aggregator" actor (eloquent_mountain/rss-feed-aggregator)
     at least once with your feed URLs as input — done
  3. Get your API token: Settings (left sidebar) -> Integrations -> copy
     your personal API token
  4. Paste it into APIFY_API_TOKEN below
  5. (Optional) On the actor's Schedules tab, set it to re-run every 15 min
     to match the original doc spec — or just click Start manually before
     running this script each time; either way this script always pulls
     whatever the LATEST run produced.

RUN (after API token filled in):
  python sentiment_pipeline.py
"""

import os
import re
import pandas as pd
from datetime import datetime, timezone
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# ---------------------------------------------------------------------------
# CONFIG — fill in your own Apify API token
# ---------------------------------------------------------------------------
APIFY_API_TOKEN = os.environ.get("APIFY_API_TOKEN", "YOUR_APIFY_API_TOKEN_HERE")
APIFY_ACTOR_ID = "eloquent_mountain/rss-feed-aggregator"   # public actor, no need to change

# ---------------------------------------------------------------------------
# STEP 3 (doc): Pull data into Python via the Apify API
# ---------------------------------------------------------------------------
def fetch_headlines(max_retries=3, initial_backoff_seconds=2):
    """
    Pulls the dataset from the actor's most recent run.
    Returns a DataFrame with columns: headline, source, timestamp.
    Requires apify-client: pip install apify-client

    Retries transient failures (DNS blips, momentary connection drops)
    automatically with exponential backoff (2s, 4s, 8s) before giving up
    and falling back to neutral — added after a real DNS resolution error
    interrupted a live run. Most such errors resolve themselves within a
    few seconds; this means a brief network hiccup no longer silently
    degrades a run that would have succeeded on a simple retry.
    """
    import time
    from apify_client import ApifyClient

    if APIFY_API_TOKEN == "YOUR_APIFY_API_TOKEN_HERE":
        raise RuntimeError(
            "Set APIFY_API_TOKEN before running this — see the setup notes "
            "at the top of this file, or MODULE_2_SETUP.md."
        )

    client = ApifyClient(APIFY_API_TOKEN)
    rows = []
    last_error = None

    for attempt in range(1, max_retries + 1):
        try:
            run_client = client.actor(APIFY_ACTOR_ID).last_run()
            items = run_client.dataset().list_items().items
            for item in items:
                # RSS Feed Aggregator's typical fields: title, link, description, pubDate
                headline = item.get("title") or item.get("headline") or item.get("text")
                ts = item.get("pubDate") or item.get("timestamp") or datetime.now(timezone.utc).isoformat()
                link = item.get("link", "") or ""
                source = next((s for s in ["reuters", "bbc", "reddit", "nytimes"] if s in link.lower()), "aggregated")
                if headline:
                    rows.append({"headline": headline, "source": source, "timestamp": ts})
            if attempt > 1:
                print(f"  [sentiment] Succeeded on retry {attempt}/{max_retries}")
            return pd.DataFrame(rows, columns=["headline", "source", "timestamp"])
        except Exception as e:
            last_error = e
            is_last_attempt = (attempt == max_retries)
            if is_last_attempt:
                print(f"  [error] Failed after {max_retries} attempts: {e}")
            else:
                wait = initial_backoff_seconds * (2 ** (attempt - 1))
                print(f"  [sentiment] Attempt {attempt}/{max_retries} failed "
                      f"({type(e).__name__}) — retrying in {wait}s...")
                time.sleep(wait)

    return pd.DataFrame(rows, columns=["headline", "source", "timestamp"])

# ---------------------------------------------------------------------------
# STEP 4 (doc): Classify each headline by sector / event type / region
# Sector categories match SECTOR_MAP in quant_project.py exactly, so the
# output plugs straight into the 5-factor scoring model.
# ---------------------------------------------------------------------------
SECTOR_KEYWORDS = {
    "AI Infra/Cloud": ["nvidia", "microsoft", "azure", "meta", "google", "alphabet",
                        "nebius", "cloud", "data center", "datacenter", "hyperscaler",
                        "openai", "gemini", "copilot", "ai infrastructure"],
    "Memory Semis": ["micron", "sandisk", "dram", "nand", "hbm", "memory chip"],
    "Semis/Foundry": ["tsmc", "taiwan semiconductor", "credo", "foundry", "chip",
                        "semiconductor"],
    "Photonics": ["nlight", "n-light", "laser", "photonics", "optical"],
    "Materials/Energy": ["cameco", "uranium", "nutrien", "fertiliser", "fertilizer",
                           "potash", "ammonia"],
    "Space/Defense": ["rocket lab", "neutron", "ge aerospace", "ondas", "drone",
                        "tmc", "deep-sea mining", "nodule", "defense", "defence"],
    "Fintech": ["robinhood", "intuit", "turbotax", "quickbooks", "fintech"],
    "AI Software/Defense-Tech": ["palantir", "sky weaver"],
    "Pharma/Healthcare": ["vertex pharmaceuticals", "eli lilly", "mounjaro",
                            "zepbound", "journavx", "casgevy"],
    "Energy/Infrastructure": ["bloom energy", "fuel cell", "data center power"],
    "Other": ["opera browser", "harmonic inc", "broadband"],
}

EVENT_KEYWORDS = {
    "escalation": ["strike", "attack", "war", "conflict", "invasion", "missile",
                    "escalat", "tension"],
    "ceasefire": ["ceasefire", "truce", "peace deal", "de-escalat", "agreement"],
    "earnings": ["earnings", "quarterly results", "guidance", "beats estimates",
                 "misses estimates", "revenue report"],
    "policy": ["federal reserve", "interest rate", "tariff", "regulation",
               "antitrust", "policy", "sanctions"],
}

REGION_KEYWORDS = {
    "Middle East": ["iran", "israel", "hormuz", "gaza", "middle east", "gulf"],
    "US": ["washington", "white house", "congress", "fed", "united states", "u.s."],
    "China": ["china", "beijing", "taiwan", "chinese"],
    "Europe": ["european union", "eu ", "brussels", "europe"],
}

def _match_any(text, keyword_dict, default="Unclassified"):
    text_lower = text.lower()
    for label, keywords in keyword_dict.items():
        if any(kw in text_lower for kw in keywords):
            return label
    return default

def classify_headline(headline):
    return {
        "sector": _match_any(headline, SECTOR_KEYWORDS, default="Unclassified"),
        "event_type": _match_any(headline, EVENT_KEYWORDS, default="general"),
        "region": _match_any(headline, REGION_KEYWORDS, default="Unspecified"),
    }

def classify_dataframe(df):
    if df.empty:
        return df.assign(sector="Unclassified", event_type="general", region="Unspecified")
    classifications = df["headline"].apply(classify_headline).apply(pd.Series)
    return pd.concat([df, classifications], axis=1)

# ---------------------------------------------------------------------------
# STEP 5 (doc): Score sentiment with VADER
# ---------------------------------------------------------------------------
def score_sentiment(df):
    analyzer = SentimentIntensityAnalyzer()
    if df.empty:
        return df.assign(compound=pd.Series(dtype=float))
    df = df.copy()
    df["compound"] = df["headline"].apply(lambda h: analyzer.polarity_scores(h)["compound"])
    return df

# ---------------------------------------------------------------------------
# STEP 6 (doc): Aggregate into a sector sentiment feed
# ---------------------------------------------------------------------------
def aggregate_sector_sentiment(df):
    """Returns a dict: sector -> average VADER compound score (-1 to +1)."""
    if df.empty:
        return {}
    return df.groupby("sector")["compound"].mean().to_dict()

def build_sentiment_factor(sector_sentiment, tickers, sector_map):
    """
    Converts per-sector VADER scores (-1 to +1) into a 0-10 factor score per
    ticker, matching the scale used by the other 4 factors in
    quant_project.py. Tickers whose sector has no headlines this run default
    to a neutral 5.0 — same honest-fallback principle as the rest of the
    project: no headlines yet means "no information," not "bad news."

    This function's OUTPUT is a drop-in replacement for
    quant_project.score_sentiment_stub().
    """
    scores = {}
    for t in tickers:
        sector = sector_map.get(t, "Other")
        compound = sector_sentiment.get(sector)
        if compound is None:
            scores[t] = 5.0   # no data this run -> neutral, not fabricated
        else:
            scores[t] = (compound + 1) * 5   # rescale -1..+1 -> 0..10
    return pd.Series(scores)

# ---------------------------------------------------------------------------
# MAIN — run the full pipeline standalone, or import the functions above
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from quant_project import TICKERS, SECTOR_MAP   # reuse the real universe

    print("Fetching headlines from configured Apify tasks...")
    raw = fetch_headlines()
    print(f"  {len(raw)} headlines pulled")

    print("Classifying by sector / event type / region...")
    classified = classify_dataframe(raw)

    print("Scoring sentiment with VADER...")
    scored = score_sentiment(classified)

    print("Aggregating into sector sentiment feed...")
    sector_feed = aggregate_sector_sentiment(scored)
    for sector, score in sorted(sector_feed.items(), key=lambda x: -x[1]):
        print(f"  {sector:28s} {score:+.3f}")

    print("\nBuilding per-ticker sentiment factor (0-10 scale)...")
    sentiment_factor = build_sentiment_factor(sector_feed, TICKERS, SECTOR_MAP)
    print(sentiment_factor.sort_values(ascending=False).round(2))

    scored.to_csv("headline_sentiment_log.csv", index=False)
    print("\nSaved headline_sentiment_log.csv")
    print("\nTo wire this into quant_project.py: replace the call to "
          "score_sentiment_stub(fund_df.index) in build_composite() with "
          "sentiment_pipeline.build_sentiment_factor(sector_feed, fund_df.index, SECTOR_MAP)")
