# Systematic Equity Research Engine

![tests](https://github.com/arjunbubbar/equity-research-engine/actions/workflows/tests.yml/badge.svg)

A five-module Python system that turns a discretionary investment process into a written-down, testable signal pipeline: sector-relative factor scoring, a news sentiment feed, a market-stress regime detector, a vectorised backtest with transaction costs, a Plotly Dash dashboard and paper order execution against Saxo's simulation API. Built alongside a live account between February and July 2026, then closed as a finished project.

The accompanying report, "Personal Investment Portfolio and Quantitative Research Project" (July 2026), holds the performance attribution and the stock-by-stock theses.

## Files

| File | Module | What it does |
|---|---|---|
| `quant_project.py` | 1, 3, 4 | Pulls prices and fundamentals (yfinance), scores 24 names 0 to 10 on five factors (momentum, fundamental quality, analyst conviction, sentiment, valuation), each normalised against its sector peers; VIX regime classifier; rule-based Long/Avoid signals; vectorised backtest with commission; scorecard heatmap, equity curve and sector attribution plots |
| `sentiment_pipeline.py` | 2 | Headlines via an Apify RSS actor (Reuters, BBC, Reddit), keyword classification by sector, event type and region, VADER compound scores aggregated to a per-sector feed that plugs into the scoring model |
| `module3_historical_validation.py` | 3 | Runs the regime classifier over VIX history and checks what it would have said in the first three weeks of the 2022 Russia-Ukraine invasion and the 2026 Iran war |
| `dashboard.py` | 5 | Plotly Dash app with five panels: scorecard, sector sentiment, active signals with plain-English reasoning, regime gauge (VIX plus geopolitical intensity), sector attribution |
| `saxo_paper_trading.py` | 5 | Submits a simulation order through the Saxo OpenAPI for every Long signal and logs entry price, reasoning and regime; manual close fills in exit price and P&L |
| `statistics_tests.py` | Statistics | Binomial test on the win rate, bootstrap confidence interval on the win/loss asymmetry ratio, t-test on daily excess returns, bootstrap interval on the Sharpe ratio |
| `test_quant_project.py`, `test_statistics.py` | Tests | 44 pytest tests covering rescaling, sector-relative scoring, sparse-data handling, regime thresholds, signal rules, backtest mechanics and the statistics module |
| `LOOKAHEAD.md` | Notes | The two look-ahead bias errors found during development, how each was found, and the fix |
| `iran_war_case_study.md` | Notes | The regime detector against the Iran war window, and what the account's numbers can and cannot claim about it |

## The two bugs that matter

The most useful thing in this repository is the record of two look-ahead bias errors found and fixed during development. They are written up in `LOOKAHEAD.md`.

1. **Point-in-time fundamentals.** The fundamentals factor was a single present-day snapshot applied across the whole backtest window, so a top-ranked strategy selected on current data showed a return against the clean benchmark that no live strategy could have earned. The code now states this limitation and the backtest's headline comparison is the equal-weighted benchmark, not the selection strategy.
2. **Live regime reading leaking into history.** Adding the geopolitical intensity score to the regime detector moved backtest alpha by about twenty percentage points from one input. Found by running the two versions side by side on identical data: today's single reading was being applied to three months of history. Fixed by splitting `classify_regime` (VIX only, used by the backtest) from `classify_regime_live` (VIX plus intensity, used only for the current read), with a regression test that fails if the historical classifier ever accepts an intensity argument.

## What the numbers can and cannot say

- 17 closed trades, 12 winners, 5 losers. The win rate (70.6 per cent) is not distinguishable from chance at this sample size (binomial p = 0.072).
- The win/loss asymmetry (3.24x) is the defensible claim: bootstrapped 95 per cent interval [1.68x, 10.29x], with every resample above 1x.
- An equal-weighted basket of the same 24 names returned +41.71 per cent over the window against the account's +43.38 per cent, which suggests the result came from name selection and loss discipline rather than sector allocation, and also that most of the return was the theme, not the model.
- Sharpe ratios over about 63 trading days carry wide uncertainty; `statistics_tests.py` reports the bootstrap interval rather than the point estimate.

## Outputs from a real run (July 2026)

Strategy against the equal-weighted 24-name basket over the live window. The gap between the two lines is the point of `LOOKAHEAD.md`.

![equity curve](equity_curve.png)

Five-factor scorecard with the sentiment column shown as the labelled neutral fallback, which is what the script prints when no Apify token is set.

![scorecard](scorecard.png)

Rolling sector attribution, and the VIX regime classifier against the 2022 and 2026 crisis windows.

![sector attribution](sector_attribution.png)

![regime validation](module3_historical_validation.png)

## Running it

```bash
pip install -r requirements.txt
cp .env.example .env            # Apify and Saxo SIM credentials; none are committed
pytest                          # 44 tests, no network needed
python quant_project.py         # scoring, signals, backtest, plots
python dashboard.py             # local Dash server on port 8050
```

Without an Apify token the sentiment factor falls back to a labelled neutral 5.0 and the regime read uses VIX only. The scripts say so on every run rather than fabricating a score.

## Status

Finished project. The account strategy is no longer run. The code is published as evidence of method, in particular the backtest hygiene, rather than as a trading recommendation.

## Author

Arjun Bubbar, BA Digital Media and Culture, King's College London. Built independently alongside the Introduction to Programming module and self-directed data science coursework.
