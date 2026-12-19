import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")
ASSETS_DIR = Path("assets")
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    bundle = joblib.load(MODEL_DIR / "best_tree_model.joblib")
    pipe = bundle["pipeline"]
    features = bundle["features"]
    model_name = bundle["model_name"]

    test_df = pd.read_csv(DATA_DIR / "test.csv")
    X_imp = pipe.named_steps["imputer"].transform(test_df[features])
    clf = pipe.named_steps["clf"]

    contribs = np.asarray(clf.predict(X_imp, pred_contrib=True))[:, :-1]
    mean_abs = pd.Series(np.abs(contribs).mean(axis=0), index=features).sort_values()

    plt.figure(figsize=(8.5, 5))
    colors = ["#6366f1" if i >= len(mean_abs) - 3 else "#475569" for i in range(len(mean_abs))]
    plt.barh(mean_abs.index, mean_abs.values, color=colors)
    plt.title(f"Global Feature Importance (Mean |SHAP| Log-Odds — {model_name.upper()})")
    plt.xlabel("Mean |SHAP Value| on 2025–2026 Test Set")
    plt.grid(axis="x", alpha=0.25)
    plt.tight_layout()

    out_path = ASSETS_DIR / "shap_importance.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved: {out_path}")
    for feat, val in mean_abs.iloc[::-1].items():
        print(f"  {feat:<20}: {val:.4f}")


if __name__ == "__main__":
    main()
