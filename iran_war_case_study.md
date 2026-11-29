# Case Study: Trading Through the 2026 Iran War
### Module 4, Step 6 — the centrepiece narrative section

## Timeline (verified)

- **28 Feb 2026** — US and Israel launch joint strikes on Iran ("Operation
  Epic Fury"), killing Iran's Supreme Leader within hours. Strait of Hormuz
  traffic collapses; by 10 March only 15 ships had transited the strait in
  the prior period. Fuel shortages ripple across Asia; the IEA's 32 member
  states release 400 million barrels of strategic reserves to cap oil
  prices. War-adjacent food/fertiliser supply chains are explicitly flagged
  by contemporaneous reporting as a second-order casualty of the conflict,
  alongside oil.
- **Late March 2026** — Nasdaq-heavy tech names confirm a correction (~10%)
  as risk-off sentiment dominates. This is the exact backdrop into which
  this account's tracked performance window opens (31-Mar-2026).
- **8 Apr 2026** — A conditional two-week ceasefire is announced, mediated
  by Pakistan. Markets begin to reprice the tail-risk scenario down.
  Skirmishing and Hormuz disruption continue intermittently through April.
- **12–17 June 2026** — A more durable 60-day ceasefire framework is agreed
  and signed by both presidents, meaningfully de-risking the geopolitical
  overhang that had been suppressing risk assets since February.

## What this means for the account's own numbers

The account's tracked +43.38% return window (Saxo "% Return in Period")
begins 31-Mar-2026 — **during the war, before the first ceasefire**, not
after the dust had settled. This matters for how the headline number should
be framed: it was not built entirely in a benign macro backdrop. A material
share of the recovery from late-March correction lows to the July high
happened *because* the geopolitical tail risk was progressively removed
(April ceasefire, June framework agreement), which is exactly the kind of
regime shift Module 3's VIX-based regime detector is designed to flag —
Elevated/Crisis conditions easing back to Normal, which is when position
sizing should scale back up.

## What the model actually said, backtested with real data

Run via `module3_historical_validation.py` against real yfinance VIX history
(daily close, not intraday):

| Crisis | Peak VIX (close) | Date | Regime classification | Sustained? |
|---|---|---|---|---|
| Russia-Ukraine invasion (24-Feb-2022) | 36.5 | 7-Mar-2022 | **Crisis** | Yes — Crisis sustained ~19 of 21 days in window |
| Iran war start (28-Feb-2026) | 29.5 | 6-Mar-2026 | **Elevated** (never Crisis) | Yes — Elevated sustained ~16 of 21 days in window |

**The Iran war never crossed the Crisis threshold by daily close** — worth
explaining rather than treating as a miss. The 35.3 figure sourced earlier
in this document was an **intraday high on 9-March**; the regime detector
uses daily **close**, which was 25.5 that same day. VIX spiking intraday and
fading by the close is common and doesn't contradict either number.

This actually **independently reproduces a finding already in the sourced
research**: contemporaneous analysis explicitly characterized the Iran war
as a "lower-amplitude, longer-lasting" volatility regime compared to sharper
shocks (Liberation Day's VIX hit 52.3; the Iran war's daily-close peak in
this window was 29.5) — driven by continued uncertainty rather than a single
violent repricing. The backtest's classification (sustained Elevated, never
Crisis) matches that characterization exactly, from a completely independent
data source (yfinance vs. the original news research).

**Honest limitation worth stating if asked:** a daily-close-only regime
detector will systematically miss flash-crisis conditions that spike and
fade within a single session. A production version monitoring intraday VIX
would have flagged Crisis briefly on 9-March even though the daily-close
series never does. This is a real, stated methodology choice, not an
oversight — and it's a legitimate "what I'd improve with more time" answer.

Note also: this window is deliberately scoped to the first ~3 weeks after
each event's start (per the doc's Step 5 spec), so it captures the initial
shock and escalation phase, not the full arc to the 8-April ceasefire —
see the earlier section of this document for the fuller sourced timeline.

## The one position this touches directly: Nutrien

Nutrien (NTR) was closed 01-Apr-2026 — three days after the war began — for
a small, controlled −4.3% loss (see `sector_attribution.md`). The original
fertiliser-cascade thesis (LNG→gas→ammonia→fertiliser pricing benefiting
NTR/CF Industries from an energy shock) was directionally about to be
proven right by the war that had just started — but the position was
already stopped out on the framework's discipline rules before that played
through. This is the most honest, interview-ready line in the whole
project: **"the macro call on the shock was right; the specific stock's
timing wasn't, and the position was sized and exited according to the same
rules as everything else — that's the point of having rules."**

## What NOT to claim

Don't imply the account was defensively positioned *because of* Iran war
foresight — there's no evidence of that in the trade log; Nutrien was
closed for ordinary stop-loss reasons, and the big winners (Nebius, Micron,
Eli Lilly) are AI-capex and pharma names with no direct Iran/oil linkage.
The honest claim is narrower and more defensible: the account was *trading
live* through a real geopolitical shock and came out with a strongly
positive, benchmark-beating result, using a consistent discipline — not
that it predicted or hedged the war itself.
