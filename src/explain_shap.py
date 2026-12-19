from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")


def extract_positive_shap(shap_values):
    if isinstance(shap_values, list):
        return np.asarray(shap_values[1])
    arr = np.asarray(shap_values)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def main() -> None:
    bundle = joblib.load(MODEL_DIR / "best_tree_model.joblib")
    pipe = bundle["pipeline"]
    features = bundle["features"]
    model_name = bundle["model_name"]

    test_df = pd.read_csv(DATA_DIR / "test.csv")
    X_test = test_df[features]

    imputer = pipe.named_steps["imputer"]
    clf = pipe.named_steps["clf"]
    X_imp = pd.DataFrame(imputer.transform(X_test), columns=features)

    explainer = shap.TreeExplainer(clf)
    sv = extract_positive_shap(explainer.shap_values(X_imp))

    mean_abs = pd.Series(np.abs(sv).mean(axis=0), index=features).sort_values(ascending=False)
    print(f"Global Feature Importance ({model_name.upper()} Mean |SHAP| on Test Set):\n")
    for feat, val in mean_abs.items():
        print(f"  {feat:<20}: {val:.4f}")

    probs = pipe.predict_proba(X_test)[:, 1]
    mask = test_df["ipo_name"].str.contains("Twistex", case=False, na=False)
    if mask.any():
        idx = int(np.where(mask)[0][0])
        row = test_df.iloc[idx]
        contrib = pd.Series(sv[idx], index=features).sort_values(key=np.abs, ascending=False)
        print(f"\nOutlier Audit: {row['ipo_name']} (Actual Gain: {row['listing_gain_pct']:.2f}%)")
        print(f"  {model_name.upper()} Predicted Probability: {probs[idx]:.2%}")
        print("  Top SHAP Drivers (log-odds impact):")
        for feat, val in contrib.head(5).items():
            sign = "+" if val >= 0 else ""
            print(f"    {feat:<20}: {sign}{val:.4f}")

    plt.figure(figsize=(9, 5.5))
    shap.summary_plot(sv, X_imp, show=False)
    plt.title(f"SHAP Feature Impact on IPO Listing Gain > 10% ({model_name.upper()})")
    plt.tight_layout()
    out_path = MODEL_DIR / "shap_summary.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved SHAP chart to: {out_path}")


if __name__ == "__main__":
    main()
