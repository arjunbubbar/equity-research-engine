"""
Statistical Significance Module
=================================
Turns point estimates ("70.6% win rate", "Sharpe 4.33") into honest
statements about whether they mean anything, given the sample size. Every
function here answers: "could this have happened by chance alone?"

Built after manually computing the win-rate significance test in
conversation and realizing it belonged in the codebase, not just chat —
this is exactly the kind of check that should run automatically, not be
re-derived by hand each time someone asks "is this actually good?"

RUN:
  python statistics_tests.py
"""
import numpy as np
import pandas as pd
from scipy import stats


def win_rate_significance(n_wins, n_trades, null_win_rate=0.5):
    """
    Binomial test: if the TRUE win rate were null_win_rate (default: a
    coin flip, i.e. no skill), what's the probability of seeing n_wins or
    more out of n_trades purely by chance?

    Returns a dict with the p-value and a plain-English verdict. p < 0.05
    is the conventional (arbitrary but standard) significance threshold.
    """
    p_value = 1 - stats.binom.cdf(n_wins - 1, n_trades, null_win_rate)
    observed_rate = n_wins / n_trades
    significant = p_value < 0.05
    return {
        "n_wins": n_wins,
        "n_trades": n_trades,
        "observed_win_rate": observed_rate,
        "null_hypothesis": f"win rate = {null_win_rate:.0%} (no skill)",
        "p_value": p_value,
        "significant_at_5pct": significant,
        "verdict": (
            f"{'REJECTS' if significant else 'FAILS TO REJECT'} the no-skill null "
            f"hypothesis at p<0.05 (p={p_value:.4f}). "
            + ("This win rate is unlikely to be pure chance."
               if significant else
               "This win rate alone cannot rule out pure chance — "
               "use magnitude-based evidence (win/loss asymmetry) instead.")
        ),
    }


def win_loss_asymmetry_significance(winning_returns, losing_returns, n_bootstrap=10000, seed=0):
    """
    Bootstrap test on the win/loss asymmetry ratio (avg winner / avg |loser|).
    Resamples winners and losers independently with replacement, rebuilds
    the ratio each time, and reports what fraction of bootstrap draws still
    show a ratio > 1 (winners bigger than losers on average) — a more
    honest confidence statement than reporting the single point estimate
    (e.g. "3.24x") with no sense of how much that could vary by chance
    given only 12 winners and 5 losers.
    """
    winning_returns = np.asarray(winning_returns, dtype=float)
    losing_returns = np.abs(np.asarray(losing_returns, dtype=float))
    rng = np.random.default_rng(seed)

    point_estimate = winning_returns.mean() / losing_returns.mean()

    boot_ratios = []
    for _ in range(n_bootstrap):
        w_sample = rng.choice(winning_returns, size=len(winning_returns), replace=True)
        l_sample = rng.choice(losing_returns, size=len(losing_returns), replace=True)
        if l_sample.mean() > 0:
            boot_ratios.append(w_sample.mean() / l_sample.mean())
    boot_ratios = np.array(boot_ratios)

    ci_low, ci_high = np.percentile(boot_ratios, [2.5, 97.5])
    frac_above_1 = (boot_ratios > 1).mean()

    return {
        "point_estimate": point_estimate,
        "bootstrap_95pct_ci": (ci_low, ci_high),
        "fraction_of_bootstrap_draws_above_1x": frac_above_1,
        "verdict": (
            f"Point estimate {point_estimate:.2f}x, 95% bootstrap CI "
            f"[{ci_low:.2f}x, {ci_high:.2f}x]. In {frac_above_1:.1%} of resamples, "
            f"winners still beat losers in magnitude — "
            + ("a robust asymmetry, not a fragile point estimate."
               if frac_above_1 > 0.95 else
               "notably less certain than the headline number alone suggests.")
        ),
    }


def alpha_significance(strategy_returns, benchmark_returns):
    """
    One-sample t-test on the daily excess return (strategy - benchmark)
    series: is the average daily outperformance distinguishable from zero,
    given the day-to-day noise? Reports both the raw t-stat (naive, assumes
    independent daily returns) and flags that daily returns are typically
    autocorrelated, so this should be treated as a rough guide, not a
    rigorous proof — full rigor would need Newey-West standard errors.
    """
    strategy_returns = pd.Series(strategy_returns).dropna()
    benchmark_returns = pd.Series(benchmark_returns).dropna()
    common_idx = strategy_returns.index.intersection(benchmark_returns.index)
    excess = strategy_returns.loc[common_idx] - benchmark_returns.loc[common_idx]

    if len(excess) < 2 or excess.std() == 0:
        return {"error": "insufficient data or zero variance — cannot compute t-test"}

    t_stat, p_value = stats.ttest_1samp(excess, 0)
    return {
        "n_days": len(excess),
        "mean_daily_excess_return": excess.mean(),
        "t_statistic": t_stat,
        "p_value": p_value,
        "significant_at_5pct": p_value < 0.05,
        "caveat": "Naive t-test assumes independent daily returns — real daily "
                  "returns are typically autocorrelated, so treat this as a rough "
                  "guide, not a publication-grade result. A rigorous version would "
                  "use Newey-West (HAC) standard errors.",
    }


def sharpe_bootstrap_ci(returns, periods=252, n_bootstrap=10000, seed=0, ci=0.95):
    """
    Bootstrap confidence interval for the annualized Sharpe ratio. A single
    Sharpe number from ~63 trading days (the real backtest window) has
    genuinely wide uncertainty — this quantifies exactly how wide, instead
    of reporting one number as if it were precise.
    """
    returns = pd.Series(returns).dropna().values
    rng = np.random.default_rng(seed)
    boot_sharpes = []
    for _ in range(n_bootstrap):
        sample = rng.choice(returns, size=len(returns), replace=True)
        if sample.std() > 0:
            boot_sharpes.append(np.sqrt(periods) * sample.mean() / sample.std())
    boot_sharpes = np.array(boot_sharpes)
    lo_pct = (1 - ci) / 2 * 100
    hi_pct = (1 - (1 - ci) / 2) * 100
    ci_low, ci_high = np.percentile(boot_sharpes, [lo_pct, hi_pct])
    point = np.sqrt(periods) * returns.mean() / returns.std()
    return {
        "point_estimate": point,
        f"{int(ci*100)}pct_bootstrap_ci": (ci_low, ci_high),
        "verdict": f"Sharpe {point:.2f}, but the {int(ci*100)}% CI is "
                   f"[{ci_low:.2f}, {ci_high:.2f}] — a wide range given the sample "
                   f"size, meaning the point estimate alone overstates precision.",
    }


if __name__ == "__main__":
    print("=== Win rate significance (real result: 12/17) ===")
    r = win_rate_significance(12, 17)
    for k, v in r.items():
        print(f"  {k}: {v}")

    print("\n=== Win/loss asymmetry bootstrap (real winners/losers) ===")
    winners = [12.3, 56.4, 52.6, 75.1, 39.4, 34.0, 22.5, 42.3, 42.7, 7.1, 20.4, 15.3]
    losers = [23.1, 19.3, 5.9, 4.3, 1.4]
    r2 = win_loss_asymmetry_significance(winners, losers)
    for k, v in r2.items():
        print(f"  {k}: {v}")
