import json
from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import xgboost as xgb


DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "log_issue_size",
    "issue_price",
    "log_qib",
    "log_hni",
    "log_rii",
    "log_total_sub",
    "qib_to_rii_ratio",
    "inst_share",
    "nifty_30d_return",
    "nifty_30d_vol",
    "india_vix",
]
TARGET = "target_gain_10pct"


class IPOMLP(nn.Module):
    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(32, 16),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def evaluate_probs(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict:
    preds = (probs >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "brier": round(float(brier_score_loss(y_true, probs)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
    }


def train_pytorch_mlp(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    X_test: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, str]:
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    prep = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    X_tr = prep.fit_transform(X_train).astype(np.float32)
    X_va = prep.transform(X_val).astype(np.float32)
    X_te = prep.transform(X_test).astype(np.float32)

    y_tr = y_train.astype(np.float32).reshape(-1, 1)
    y_va = y_val.astype(np.float32).reshape(-1, 1)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=32,
        shuffle=True,
        drop_last=True,
    )

    model = IPOMLP(X_tr.shape[1]).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

    X_va_t = torch.from_numpy(X_va).to(device)
    y_va_t = torch.from_numpy(y_va).to(device)
    X_te_t = torch.from_numpy(X_te).to(device)

    best_loss = float("inf")
    best_state = None

    for _ in range(120):
        model.train()
        for bx, by in train_loader:
            bx = bx.to(device)
            by = by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(criterion(model(X_va_t), y_va_t).item())
            if val_loss < best_loss:
                best_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        val_probs = torch.sigmoid(model(X_va_t)).cpu().numpy().ravel()
        test_probs = torch.sigmoid(model(X_te_t)).cpu().numpy().ravel()

    torch.save(best_state, MODEL_DIR / "pytorch_mlp.pt")
    joblib.dump(prep, MODEL_DIR / "pytorch_scaler.joblib")
    return val_probs, test_probs, str(device)


def main() -> None:
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    X_train, y_train = train_df[FEATURES], train_df[TARGET].values
    X_val, y_val = val_df[FEATURES], val_df[TARGET].values
    X_test, y_test = test_df[FEATURES], test_df[TARGET].values

    tabular_models = {
        "logreg": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, C=0.5, random_state=42)),
            ]
        ),
        "rf": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=5,
                        min_samples_leaf=8,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "xgb": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    xgb.XGBClassifier(
                        n_estimators=200,
                        max_depth=3,
                        learning_rate=0.04,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_lambda=2.0,
                        eval_metric="logloss",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "lgbm": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    lgb.LGBMClassifier(
                        n_estimators=200,
                        max_depth=3,
                        num_leaves=7,
                        learning_rate=0.04,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        min_child_samples=15,
                        reg_lambda=2.0,
                        random_state=42,
                        verbose=-1,
                    ),
                ),
            ]
        ),
    }

    val_preds = val_df[["date", "ipo_name", "qib", "total_sub", "listing_gain_pct", TARGET]].copy()
    test_preds = test_df[["date", "ipo_name", "qib", "total_sub", "listing_gain_pct", TARGET]].copy()

    results = {}
    fitted_trees = {}

    for key, pipe in tabular_models.items():
        pipe.fit(X_train, y_train)
        v_prob = pipe.predict_proba(X_val)[:, 1]
        t_prob = pipe.predict_proba(X_test)[:, 1]

        val_preds[f"prob_{key}"] = v_prob
        test_preds[f"prob_{key}"] = t_prob

        results[key] = {
            "val": evaluate_probs(y_val, v_prob),
            "test": evaluate_probs(y_test, t_prob),
        }
        if key in {"rf", "xgb", "lgbm"}:
            fitted_trees[key] = pipe

    mlp_val, mlp_test, device_used = train_pytorch_mlp(X_train, y_train, X_val, y_val, X_test)
    val_preds["prob_mlp"] = mlp_val
    test_preds["prob_mlp"] = mlp_test
    results["mlp"] = {
        "val": evaluate_probs(y_val, mlp_val),
        "test": evaluate_probs(y_test, mlp_test),
    }

    best_overall = max(results, key=lambda k: results[k]["val"]["roc_auc"])
    best_tree = max(fitted_trees, key=lambda k: results[k]["val"]["roc_auc"])

    joblib.dump(
        {"model_name": best_tree, "pipeline": fitted_trees[best_tree], "features": FEATURES},
        MODEL_DIR / "best_tree_model.joblib",
    )
    if best_overall in tabular_models:
        joblib.dump(
            {"model_name": best_overall, "pipeline": tabular_models[best_overall], "features": FEATURES},
            MODEL_DIR / "best_model.joblib",
        )

    val_preds.to_csv(DATA_DIR / "val_predictions.csv", index=False)
    test_preds.to_csv(DATA_DIR / "test_predictions.csv", index=False)

    summary = {
        "pytorch_device": device_used,
        "best_overall_by_val_auc": best_overall,
        "best_tree_for_shap": best_tree,
        "features": FEATURES,
        "metrics": results,
    }
    (MODEL_DIR / "model_benchmark.json").write_text(json.dumps(summary, indent=2))

    print(f"PyTorch MLP trained on: {device_used}\n")
    print(f"{'Model':<8} | {'Val AUC':>8} | {'Test AUC':>8} | {'Test F1':>8} | {'Test Brier':>10}")
    print("-" * 55)
    for key, m in results.items():
        print(
            f"{key:<8} | {m['val']['roc_auc']:>8.4f} | {m['test']['roc_auc']:>8.4f} | "
            f"{m['test']['f1']:>8.4f} | {m['test']['brier']:>10.4f}"
        )
    print(f"\nWinner (selected strictly on Val AUC): {best_overall}")
    print(f"Saved best tree model for SHAP       : {best_tree}")


if __name__ == "__main__":
    main()
