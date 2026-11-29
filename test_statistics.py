"""
Tests for statistics_tests.py — verifies the significance testing functions
themselves are correct, using known/constructed cases with predictable answers.
"""
import numpy as np
import pytest
import statistics_tests as st


class TestWinRateSignificance:
    def test_exact_coin_flip_not_significant(self):
        """50% win rate should never be flagged significant vs a 50% null."""
        r = st.win_rate_significance(n_wins=10, n_trades=20, null_win_rate=0.5)
        assert r["significant_at_5pct"] == False
        assert r["p_value"] > 0.4

    def test_overwhelming_win_rate_is_significant(self):
        r = st.win_rate_significance(n_wins=19, n_trades=20, null_win_rate=0.5)
        assert r["significant_at_5pct"] == True
        assert r["p_value"] < 0.01

    def test_matches_manually_verified_real_result(self):
        """Regression test: locks in the exact real-data result already
        verified by hand (p=0.0717 for 12/17) so a future code change
        can't silently alter this without being caught."""
        r = st.win_rate_significance(n_wins=12, n_trades=17)
        assert abs(r["p_value"] - 0.0717) < 0.001
        assert r["significant_at_5pct"] == False


class TestWinLossAsymmetry:
    def test_identical_win_loss_gives_ratio_near_one(self):
        winners = [10.0, 10.0, 10.0]
        losers = [10.0, 10.0, 10.0]
        r = st.win_loss_asymmetry_significance(winners, losers, n_bootstrap=1000)
        assert abs(r["point_estimate"] - 1.0) < 1e-9

    def test_big_winners_small_losers_gives_high_ratio(self):
        winners = [50.0, 60.0, 55.0]
        losers = [2.0, 3.0, 1.5]
        r = st.win_loss_asymmetry_significance(winners, losers, n_bootstrap=1000)
        assert r["point_estimate"] > 10
        assert r["fraction_of_bootstrap_draws_above_1x"] > 0.9

    def test_real_data_matches_reported_324x(self):
        winners = [12.3, 56.4, 52.6, 75.1, 39.4, 34.0, 22.5, 42.3, 42.7, 7.1, 20.4, 15.3]
        losers = [23.1, 19.3, 5.9, 4.3, 1.4]
        r = st.win_loss_asymmetry_significance(winners, losers)
        assert abs(r["point_estimate"] - 3.24) < 0.01


class TestAlphaSignificance:
    def test_identical_series_gives_zero_excess(self):
        import pandas as pd
        rets = pd.Series([0.01, -0.005, 0.02, 0.0, -0.01])
        r = st.alpha_significance(rets, rets)
        assert "error" in r  # zero variance in excess -> can't compute t-test

    def test_consistently_outperforming_strategy_is_significant(self):
        import pandas as pd
        rng = np.random.default_rng(1)
        bench = pd.Series(rng.normal(0.0005, 0.01, 200))
        strat = bench + 0.003  # consistent, real outperformance every day
        r = st.alpha_significance(strat, bench)
        assert r["significant_at_5pct"] == True
        assert r["mean_daily_excess_return"] > 0


class TestSharpeBootstrap:
    def test_ci_contains_point_estimate(self):
        rng = np.random.default_rng(2)
        rets = rng.normal(0.001, 0.02, 63)  # ~3-month window, matching real project
        r = st.sharpe_bootstrap_ci(rets)
        ci_key = [k for k in r if "ci" in k][0]
        lo, hi = r[ci_key]
        assert lo <= r["point_estimate"] <= hi

    def test_short_window_gives_wide_ci(self):
        """A 63-day window should give a visibly wide CI, not false precision."""
        rng = np.random.default_rng(3)
        rets = rng.normal(0.001, 0.02, 63)
        r = st.sharpe_bootstrap_ci(rets)
        ci_key = [k for k in r if "ci" in k][0]
        lo, hi = r[ci_key]
        assert (hi - lo) > 2.0  # wide range expected at this sample size


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
