"""
Module 3, Step 5 — Historical Regime Validation
=================================================
Pulls VIX back to Jan 2022 and checks how the regime classifier would have
flagged two real crises: the Russia-Ukraine invasion (24-Feb-2022) and the
Iran war (28-Feb-2026, "Operation Epic Fury"). Uses the VIX-ONLY classifier
(classify_regime), not the VIX+intensity version — Module 2 only gives a
CURRENT headline snapshot, there's no way to get 2022 headline data
retroactively. This is a real limitation, stated plainly rather than
worked around.

The Iran war numbers here should roughly match the sourced VIX levels
already documented in iran_war_case_study.md (35.3 on 9-Mar, 24.92 on
12-Mar, etc) — this script is a chance to cross-check that real research
against a live yfinance pull of the same period.

RUN:
  python module3_historical_validation.py
"""
import pandas as pd
import matplotlib.pyplot as plt
from quant_project import pull_vix, classify_regime, END

EVENTS = {
    "Russia-Ukraine invasion": "2022-02-24",
    "Iran war start (Op. Epic Fury)": "2026-02-28",
}

def run():
    print("Pulling VIX history back to Jan 2022 (this covers ~4.5 years, may take a moment)...")
    vix = pull_vix("2022-01-01", END)
    regime, mult = classify_regime(vix)

    for name, date_str in EVENTS.items():
        date = pd.Timestamp(date_str)
        window = regime.loc[date - pd.Timedelta(days=3): date + pd.Timedelta(days=21)]
        if window.empty:
            print(f"\n--- {name} ({date_str}) --- NO DATA IN WINDOW (market holiday/date issue?)")
            continue
        vix_window = vix.loc[window.index]
        sizing = window.map({"Normal": "100%", "Elevated": "70%", "Crisis": "50%"})
        summary = pd.DataFrame({"VIX": vix_window.round(1), "Regime": window, "Sizing": sizing})
        print(f"\n--- {name} ({date_str}) ---")
        print(summary.to_string())
        peak_vix = vix_window.max()
        peak_date = vix_window.idxmax()
        print(f"  Peak VIX in window: {peak_vix:.1f} on {peak_date.date()} "
              f"-> classified as {regime.loc[peak_date]}")

    plt.figure(figsize=(12, 5))
    plt.plot(vix.index, vix, label="VIX", color="black", linewidth=1)
    plt.axhline(20, color="orange", linestyle="--", linewidth=0.8, label="Elevated threshold (20)")
    plt.axhline(30, color="red", linestyle="--", linewidth=0.8, label="Crisis threshold (30)")
    for name, date_str in EVENTS.items():
        d = pd.Timestamp(date_str)
        plt.axvline(d, color="purple", linestyle=":", linewidth=1)
        plt.text(d, vix.max() * 0.95, name, rotation=90, fontsize=7, va="top")
    plt.legend(fontsize=8)
    plt.title("Module 3 Step 5 — VIX Regime Classifier vs Real Crises (2022–2026)")
    plt.ylabel("VIX")
    plt.tight_layout()
    plt.savefig("module3_historical_validation.png", dpi=150)
    plt.close()
    print("\nSaved module3_historical_validation.png")
    print("\nHonest limitation: this uses VIX-only classification (classify_regime),")
    print("not the VIX+intensity version — Module 2's headline data doesn't exist")
    print("retroactively for 2022, so intensity can't be backtested, only used live.")

if __name__ == "__main__":
    run()
