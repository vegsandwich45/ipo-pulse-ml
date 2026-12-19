import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")
LOT_SIZE_INR = 15000.0


def strategy_stats(df: pd.DataFrame, mask: pd.Series, name: str) -> tuple[dict, pd.Series]:
    selected = df[mask].copy()
    n = len(selected)
    if n == 0:
        return (
            {
                "Strategy": name,
                "IPOs": 0,
                "Hit >0%": "0.0%",
                "Hit >10%": "0.0%",
                "Avg Gain%": 0.0,
                "Worst%": 0.0,
                "Total Profit (INR)": 0.0,
            },
            pd.Series(0.0, index=df.index),
        )

    gains = selected["listing_gain_pct"]
    pnl_per_row = np.where(mask, LOT_SIZE_INR * (df["listing_gain_pct"] / 100.0), 0.0)
    cum_pnl = pd.Series(pnl_per_row, index=df.index).cumsum()

    stats = {
        "Strategy": name,
        "IPOs": n,
        "Hit >0%": f"{(gains > 0).mean() * 100:.1f}%",
        "Hit >10%": f"{(gains > 10).mean() * 100:.1f}%",
        "Avg Gain%": round(float(gains.mean()), 2),
        "Worst%": round(float(gains.min()), 2),
        "Total Profit (INR)": round(float(pnl_per_row.sum()), 0),
    }
    return stats, cum_pnl


def tune_threshold_on_val(val_df: pd.DataFrame, prob_col: str) -> float:
    best_thresh = 0.50
    best_score = -float("inf")

    for thresh in [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
        sub = val_df[val_df[prob_col] >= thresh]
        if len(sub) < 15:
            continue
        mean_gain = sub["listing_gain_pct"].mean()
        std_gain = sub["listing_gain_pct"].std() + 1e-6
        score = mean_gain / std_gain
        if score > best_score:
            best_score = score
            best_thresh = thresh

    return best_thresh


def main() -> None:
    bench = json.loads((MODEL_DIR / "model_benchmark.json").read_text())
    best_model = bench["best_overall_by_val_auc"]
    prob_col = f"prob_{best_model}"

    val_df = pd.read_csv(DATA_DIR / "val_predictions.csv", parse_dates=["date"])
    test_df = pd.read_csv(DATA_DIR / "test_predictions.csv", parse_dates=["date"])

    thresh = tune_threshold_on_val(val_df, prob_col)

    all_mask = pd.Series(True, index=test_df.index)
    qib_mask = test_df["qib"] >= 10.0
    ml_mask = test_df[prob_col] >= thresh

    rows = []
    curves = {}
    for label, mask in [
        ("Apply to All IPOs", all_mask),
        ("Rule: QIB >= 10x", qib_mask),
        (f"ML ({best_model} >= {thresh:.2f})", ml_mask),
    ]:
        stats, curve = strategy_stats(test_df, mask, label)
        rows.append(stats)
        curves[label] = curve

    summary_df = pd.DataFrame(rows)
    print(f"Backtest Period : {test_df['date'].min().date()} to {test_df['date'].max().date()} ({len(test_df)} IPOs)")
    print(f"Capital per IPO : INR {LOT_SIZE_INR:,.0f} (1 retail lot)")
    print(f"Tuned Threshold : {thresh:.2f} (locked on Validation set)\n")
    print(summary_df.to_string(index=False))

    false_positives = (
        test_df[ml_mask & (test_df["listing_gain_pct"] < 0)]
        .sort_values("listing_gain_pct")
        .head(5)
    )
    print("\nTop Worst False Positives (ML predicted gain, listed at a loss):")
    if false_positives.empty:
        print("None in test set.")
    else:
        print(
            false_positives[["date", "ipo_name", "qib", "total_sub", prob_col, "listing_gain_pct"]]
            .to_string(index=False)
        )

    plt.figure(figsize=(10, 5))
    for label, curve in curves.items():
        plt.plot(test_df["date"], curve, label=label, linewidth=2)
    plt.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    plt.title(f"Indian IPO Listing-Day Backtest (INR {LOT_SIZE_INR:,.0f} per IPO, Test Set)")
    plt.xlabel("Listing Date")
    plt.ylabel("Cumulative Profit (INR)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    chart_path = MODEL_DIR / "backtest_equity_curve.png"
    plt.savefig(chart_path, dpi=150)
    print(f"\nSaved equity curve to: {chart_path}")


if __name__ == "__main__":
    main()
