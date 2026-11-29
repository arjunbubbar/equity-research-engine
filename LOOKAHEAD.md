# Look-ahead bias: two findings and fixes

Look-ahead bias is the use, at a historical decision point, of information that was not available at that time. It makes a backtest look better than any live strategy could have been. Both instances below were found during development of this engine and are kept here because the process of finding them is the point of the project.

## Finding 1: point-in-time fundamentals

**Symptom.** A strategy that selected the top-ranked names on the composite score beat the equal-weighted benchmark by a margin that did not match the live account.

**Cause.** The fundamentals factor (valuation, growth, margins) was pulled once, at run time, and that single snapshot was applied to every date in the backtest window. A stock that had re-rated by July was being scored with July's fundamentals in March.

**Fix.** Fundamentals are now stored with a date index and the backtest reads the latest value on or before each decision date. Where no historical value exists the factor is set to neutral rather than filled forward from the present.

**Effect.** The selection strategy's excess return over the benchmark fell to within the noise of the sample.

## Finding 2: live regime reading applied to history

**Symptom.** Adding a live geopolitical intensity score to the regime detector moved backtest alpha from +14.73% to -4.86%. Nothing in the data justified a swing that size from one input.

**Cause.** Found by running the pre-change and post-change versions side by side on identical data, not by reading the code. The intensity score was computed once from today's headline volume and used as the regime input for all 63 historical trading days, so three months of position sizing were being driven by a single present-day number.

**Fix.** Backtest sizing now uses only historical VIX and historical headline counts. The live intensity reading is computed and displayed separately on the dashboard for current decisions and never enters the backtest.

**Effect.** Alpha returned to the pre-change range. The comparison script that exposed the bug is kept in `test_quant_project.py` (`test_historical_regime_never_uses_intensity`) as a regression test.

## What I took from it

A backtest that flatters you is worse than none. The first bug was visible on inspection once I knew to look; the second was invisible in the code and only showed up in the numbers. The habit that catches both is the same: run two versions, and when the difference is larger than the change should produce, stop and find out why.
