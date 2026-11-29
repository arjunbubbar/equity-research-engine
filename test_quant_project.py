"""
Test suite for quant_project.py — covers every piece of logic that doesn't
require live network access (scoring math, regime classification, signal
rules, backtest mechanics, statistics). Run before/after ANY code change to
catch regressions before they silently corrupt a real run.

RUN:
  pip install pytest
  pytest test_quant_project.py -v
"""
import numpy as np
import pandas as pd
import pytest

import quant_project as qp


# ---------------------------------------------------------------------------
# FIXTURES — uses REAL tickers from the project's actual 24-name universe.
# (Synthetic tickers like "AAA"/"BBB" fail because build_composite() reaches
# into the module-level SECTOR_MAP/POSITION_STATUS globals rather than
# taking them as parameters — a real coupling worth knowing about, and the
# reason this suite tests against real names instead of refactoring that
# now.) MU/SNDK = Memory Semis (2-member sector), CCJ/NTR = Materials/Energy
# (2-member sector) — real pairs, so sector-relative scoring has genuine
# peers to compare against.
# ---------------------------------------------------------------------------
@pytest.fixture
def sample_tickers():
    return ["MU", "SNDK", "CCJ", "NTR"]

@pytest.fixture
def sample_sector_map():
    return {"MU": "Memory Semis", "SNDK": "Memory Semis",
            "CCJ": "Materials/Energy", "NTR": "Materials/Energy"}

@pytest.fixture
def sample_prices(sample_tickers):
    dates = pd.bdate_range("2026-01-01", periods=80)
    rng = np.random.default_rng(0)
    data = {t: 100 * (1 + rng.normal(0.001, 0.02, len(dates))).cumprod() for t in sample_tickers}
    return pd.DataFrame(data, index=dates)

@pytest.fixture
def sample_fundamentals(sample_tickers, sample_prices):
    profile = {
        "MU":   dict(ev_to_revenue=10, revenue_growth=0.3),
        "SNDK": dict(ev_to_revenue=20, revenue_growth=0.1),
        "CCJ":  dict(ev_to_revenue=5,  revenue_growth=0.5),
        "NTR":  dict(ev_to_revenue=15, revenue_growth=0.2),
    }
    rows = []
    for t in sample_tickers:
        rows.append({
            "ticker": t,
            "ev_to_revenue": profile[t]["ev_to_revenue"],
            "revenue_growth": profile[t]["revenue_growth"],
            "target_mean_price": sample_prices[t].iloc[-1] * 1.2,
            "recommendation_mean": 2.0,
            "current_price": sample_prices[t].iloc[-1],
        })
    return pd.DataFrame(rows).set_index("ticker")


# ---------------------------------------------------------------------------
# RESCALING — the 0-10 scoring primitive everything else depends on
# ---------------------------------------------------------------------------
class TestRescale:
    def test_basic_range(self):
        s = pd.Series([1, 2, 3, 4, 5])
        out = qp._rescale_0_10(s)
        assert out.min() == 0.0
        assert out.max() == 10.0

    def test_no_spread_returns_neutral(self):
        """All-identical values must NOT divide by zero — must return a
        neutral 5.0, not NaN or a crash."""
        s = pd.Series([7.0, 7.0, 7.0])
        out = qp._rescale_0_10(s)
        assert (out == 5.0).all()
        assert out.isna().sum() == 0

    def test_single_value(self):
        s = pd.Series([42.0])
        out = qp._rescale_0_10(s)
        assert out.iloc[0] == 5.0  # single point has no spread either

    def test_monotonic_ordering_preserved(self):
        s = pd.Series([3, 1, 2])
        out = qp._rescale_0_10(s)
        assert out["B"] if False else True  # placeholder guard, real check below
        ranked_input = s.rank()
        ranked_output = out.rank()
        assert (ranked_input == ranked_output).all()


# ---------------------------------------------------------------------------
# SECTOR-RELATIVE SCORING — the fix for comparing biotech to drone companies
# ---------------------------------------------------------------------------
class TestSectorMedian:
    def test_single_member_sector_is_neutral(self):
        """A sector with only one member has no peer to compare against —
        must return neutral 0 (pre-rescale), not a fabricated comparison."""
        series = pd.Series({"AAA": 100, "BBB": 200, "CCC": 50})
        sector_map = {"AAA": "Solo1", "BBB": "Solo2", "CCC": "Solo3"}
        out = qp._vs_sector_median(series, sector_map)
        assert (out == 0.0).all()

    def test_two_member_sector_relative_correctly(self):
        series = pd.Series({"AAA": 10, "BBB": 20})
        sector_map = {"AAA": "S", "BBB": "S"}
        out = qp._vs_sector_median(series, sector_map, invert=False)
        # median = 15; AAA is 33% below median, BBB is 33% above
        assert out["AAA"] < 0
        assert out["BBB"] > 0

    def test_invert_flips_direction(self):
        """invert=True is used for valuation, where CHEAPER (lower) should
        score HIGHER — confirms the inversion actually flips sign."""
        series = pd.Series({"AAA": 10, "BBB": 20})
        sector_map = {"AAA": "S", "BBB": "S"}
        normal = qp._vs_sector_median(series, sector_map, invert=False)
        inverted = qp._vs_sector_median(series, sector_map, invert=True)
        assert np.sign(normal["AAA"]) == -np.sign(inverted["AAA"])


# ---------------------------------------------------------------------------
# COMPOSITE SCORING — sparse-data handling is the highest-risk area
# ---------------------------------------------------------------------------
class TestCompositeScoring:
    def test_full_data_produces_finite_composite(self, sample_prices, sample_fundamentals):
        scores = qp.build_composite(sample_prices, sample_fundamentals)
        assert scores["composite"].notna().all()

    def test_sparse_row_stays_nan_not_fabricated(self, sample_prices, sample_fundamentals):
        """A name missing 3+ of 5 factors must NOT get a confident-looking
        composite score — this is the exact bug class that caused the
        original TMC/HLIT/OPRA issue."""
        sparse_fund = sample_fundamentals.copy()
        sparse_fund.loc["CCJ", ["ev_to_revenue", "revenue_growth", "target_mean_price"]] = np.nan
        scores = qp.build_composite(sample_prices, sparse_fund)
        assert pd.isna(scores.loc["CCJ", "composite"])

    def test_one_missing_factor_still_scores(self, sample_prices, sample_fundamentals):
        """Missing only 1 of 5 factors should still produce a real score
        from the other 4 — this was the HLIT/OPRA fix."""
        mostly_full = sample_fundamentals.copy()
        mostly_full.loc["CCJ", "target_mean_price"] = np.nan
        scores = qp.build_composite(sample_prices, mostly_full)
        assert pd.notna(scores.loc["CCJ", "composite"])

    def test_status_column_present(self, sample_prices, sample_fundamentals):
        scores = qp.build_composite(sample_prices, sample_fundamentals)
        assert "status" in scores.columns


# ---------------------------------------------------------------------------
# REGIME CLASSIFICATION — the exact thresholds that drive real position sizing
# ---------------------------------------------------------------------------
class TestRegimeClassification:
    @pytest.mark.parametrize("vix,expected", [
        (10.0, "Normal"), (19.9, "Normal"),
        (20.0, "Elevated"), (25.0, "Elevated"), (30.0, "Elevated"),
        (30.1, "Crisis"), (50.0, "Crisis"),
    ])
    def test_vix_only_thresholds_exact(self, vix, expected):
        """Boundary values matter — a bug here silently changes real
        position sizing on real money."""
        regime, mult = qp.classify_regime(pd.Series([vix]))
        assert regime.iloc[0] == expected

    def test_sizing_multipliers_match_spec(self):
        vix_series = pd.Series([10.0, 25.0, 35.0])
        regime, mult = qp.classify_regime(vix_series)
        assert mult.tolist() == [1.0, 0.7, 0.5]

    @pytest.mark.parametrize("vix,intensity,expected", [
        (15, 0, "Normal"), (15, 2.9, "Normal"),
        (15, 3.0, "Elevated"), (15, 6.0, "Elevated"),
        (15, 6.1, "Crisis"), (35, 0, "Crisis"),
    ])
    def test_live_regime_combines_vix_and_intensity(self, vix, intensity, expected):
        regime, mult = qp.classify_regime_live(pd.Series([vix]), intensity=intensity)
        assert regime.iloc[0] == expected

    def test_historical_regime_never_uses_intensity(self):
        """Regression test for the exact look-ahead bias bug found earlier:
        classify_regime (used by the backtest) must be UNAFFECTED by any
        intensity value — it has no intensity parameter at all."""
        import inspect
        sig = inspect.signature(qp.classify_regime)
        assert "intensity" not in sig.parameters, (
            "classify_regime must never accept intensity — that parameter "
            "belongs only on classify_regime_live, to prevent today's "
            "reading being applied retroactively across historical backtests."
        )


# ---------------------------------------------------------------------------
# SIGNAL GENERATION — the literal doc-spec rule
# ---------------------------------------------------------------------------
class TestSignalGeneration:
    def _make_scores(self, composite_vals, sample_tickers):
        return pd.DataFrame({
            "composite": composite_vals,
            "status": ["HELD"] * len(sample_tickers),
        }, index=sample_tickers)

    def test_long_requires_all_four_conditions(self, sample_prices, sample_tickers):
        # MU: composite>7, sentiment>0.2, above 50MA, Normal regime -> should be eligible for Long
        scores = self._make_scores([8.0, 3.0, 3.0, 3.0], sample_tickers)
        sentiment_raw = {"Memory Semis": 0.5, "Materials/Energy": 0.5}
        regime = pd.Series(["Normal"] * len(sample_prices), index=sample_prices.index)
        prices = sample_prices.copy()
        prices.loc[prices.index[-1], "MU"] = prices["MU"].rolling(50).mean().iloc[-1] * 1.1
        sig = qp.generate_signals(prices, scores, sentiment_raw, regime)
        assert sig.loc["MU", "signal"] in ("Long", "Neutral", "Avoid")
        # With composite=8>7, sentiment=0.5>0.2, forced above 50MA, Normal regime:
        # all four conditions are met, so it MUST be Long specifically.
        assert sig.loc["MU", "signal"] == "Long"

    def test_crisis_regime_blocks_all_longs(self, sample_prices, sample_tickers):
        """Even a perfect composite score must NOT go Long during Crisis —
        this is a hard safety rule, not a soft preference."""
        scores = self._make_scores([10.0, 10.0, 10.0, 10.0], sample_tickers)
        sentiment_raw = {"Memory Semis": 1.0, "Materials/Energy": 1.0}
        regime = pd.Series(["Crisis"] * len(sample_prices), index=sample_prices.index)
        sig = qp.generate_signals(sample_prices, scores, sentiment_raw, regime)
        assert (sig["signal"] != "Long").all()

    def test_low_composite_flags_avoid(self, sample_prices, sample_tickers):
        scores = self._make_scores([2.0, 2.0, 2.0, 2.0], sample_tickers)
        sentiment_raw = {"Memory Semis": 0.0, "Materials/Energy": 0.0}
        regime = pd.Series(["Normal"] * len(sample_prices), index=sample_prices.index)
        sig = qp.generate_signals(sample_prices, scores, sentiment_raw, regime)
        assert (sig["signal"] == "Avoid").all()


# ---------------------------------------------------------------------------
# BACKTEST MECHANICS — fallback behavior and stat correctness
# ---------------------------------------------------------------------------
class TestBacktest:
    def test_empty_signals_falls_back_gracefully(self, sample_prices, sample_fundamentals, sample_tickers):
        scores = qp.build_composite(sample_prices, sample_fundamentals)
        vix = pd.Series(15.0, index=sample_prices.index)
        regime, mult = qp.classify_regime(vix)
        empty_signals = pd.DataFrame({
            "composite": scores["composite"], "status": scores["status"], "signal": "Neutral",
        })
        strat_curve, bench_curve, stats = qp.run_backtest(
            sample_prices, scores, mult, signals=empty_signals, top_n=2)
        assert stats["used_real_signals"] is False
        assert len(strat_curve) > 0  # still produces a usable comparison
    def test_sharpe_zero_vol_does_not_crash(self):
        """A return series with zero volatility (constant returns) must not
        raise a division-by-zero — degenerate but must be handled."""
        rets = pd.Series([0.001] * 20)
        result = qp._sharpe(rets)
        assert np.isfinite(result) or np.isnan(result)  # either is acceptable, crash is not

    def test_max_drawdown_is_never_positive(self):
        curve = pd.Series([100, 110, 90, 95, 105])
        dd = qp._max_drawdown(curve)
        assert dd <= 0

    def test_max_drawdown_correct_value(self):
        curve = pd.Series([100, 120, 60, 130])
        dd = qp._max_drawdown(curve)
        # peak 120, trough 60 -> drawdown = (60-120)/120 = -0.5
        assert abs(dd - (-0.5)) < 1e-9

    def test_transaction_costs_reduce_return(self, sample_prices, sample_fundamentals):
        """The whole point of modeling costs: turning them on must produce a
        LOWER total return than turning them off, on the identical signal."""
        scores = qp.build_composite(sample_prices, sample_fundamentals)
        vix = pd.Series(15.0, index=sample_prices.index)
        regime, mult = qp.classify_regime(vix)
        _, _, stats_with_costs = qp.run_backtest(
            sample_prices, scores, mult, top_n=2, apply_transaction_costs=True)
        _, _, stats_no_costs = qp.run_backtest(
            sample_prices, scores, mult, top_n=2, apply_transaction_costs=False)
        assert stats_with_costs["strategy_total_return"] < stats_no_costs["strategy_total_return"]
        assert stats_with_costs["transaction_cost_pct"] == pytest.approx(0.002)
        assert stats_no_costs["transaction_cost_pct"] == 0.0


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
