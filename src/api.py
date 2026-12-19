import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
from pathlib import Path
from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
import torch
import torch.nn as nn
import yfinance as yf

torch.set_num_threads(1)

DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")
STATIC_DIR = Path("static")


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


tree_bundle = joblib.load(MODEL_DIR / "best_tree_model.joblib")
tree_pipe = tree_bundle["pipeline"]
FEATURES = tree_bundle["features"]
TREE_NAME = tree_bundle["model_name"]
tree_imputer = tree_pipe.named_steps["imputer"]
tree_clf = tree_pipe.named_steps["clf"]
if hasattr(tree_clf, "set_params"):
    try:
        tree_clf.set_params(n_jobs=1)
    except Exception:
        pass

mlp_scaler = joblib.load(MODEL_DIR / "pytorch_scaler.joblib")
mlp_model = IPOMLP(len(FEATURES))
mlp_model.load_state_dict(
    torch.load(MODEL_DIR / "pytorch_mlp.pt", map_location="cpu", weights_only=True)
)
mlp_model.eval()

BENCHMARK = json.loads((MODEL_DIR / "model_benchmark.json").read_text())
TEST_PREDS = pd.read_csv(DATA_DIR / "test_predictions.csv")

app = FastAPI(title="IPO Pulse ML API", version="1.0.0")


class IPOPredictRequest(BaseModel):
    ipo_name: str = Field(default="Sample Mainboard IPO")
    issue_size: float = Field(gt=0, description="Issue size in INR Crores")
    issue_price: float = Field(gt=0, description="Upper price band in INR")
    qib: float = Field(ge=0, description="QIB subscription multiplier")
    hni: float = Field(ge=0, description="HNI/NII subscription multiplier")
    rii: float = Field(ge=0, description="Retail (RII) subscription multiplier")
    total_sub: float = Field(ge=0, description="Total subscription multiplier")
    nifty_30d_return: float = Field(default=1.5, description="Trailing 30-day Nifty 50 return %")
    nifty_30d_vol: float = Field(default=13.5, description="Trailing 30-day annualized Nifty volatility %")
    india_vix: float = Field(default=14.0, description="India VIX level")


def compute_native_shap(X_imp: np.ndarray) -> np.ndarray:
    if TREE_NAME == "lgbm":
        contribs = np.asarray(tree_clf.predict(X_imp, pred_contrib=True))
        return contribs[0, :-1]
    if TREE_NAME == "xgb":
        import xgboost as xgb
        contribs = tree_clf.get_booster().predict(xgb.DMatrix(X_imp), pred_contribs=True)
        return np.asarray(contribs)[0, :-1]
    importances = getattr(tree_clf, "feature_importances_", np.zeros(len(FEATURES)))
    return np.asarray(importances)


@app.get("/", response_class=HTMLResponse)
def serve_dashboard() -> HTMLResponse:
    return HTMLResponse(content=(STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/live-market")
def live_market() -> dict:
    try:
        nifty = yf.download("^NSEI", period="3mo", progress=False)["Close"]
        vix = yf.download("^INDIAVIX", period="1mo", progress=False)["Close"]
        if isinstance(nifty, pd.DataFrame):
            nifty = nifty.iloc[:, 0]
        if isinstance(vix, pd.DataFrame):
            vix = vix.iloc[:, 0]
        nifty = nifty.dropna()
        vix = vix.dropna()

        ret_30d = float(nifty.pct_change(21).iloc[-1] * 100.0)
        vol_30d = float(nifty.pct_change().rolling(21).std().iloc[-1] * np.sqrt(252) * 100.0)
        latest_vix = float(vix.iloc[-1])

        return {
            "source": "live_yfinance",
            "as_of": str(nifty.index[-1].date()),
            "nifty_30d_return": round(ret_30d, 2),
            "nifty_30d_vol": round(vol_30d, 2),
            "india_vix": round(latest_vix, 2),
        }
    except Exception:
        return {
            "source": "fallback",
            "as_of": "default",
            "nifty_30d_return": 1.5,
            "nifty_30d_vol": 13.5,
            "india_vix": 14.0,
        }


@app.post("/api/predict")
def predict_ipo(req: IPOPredictRequest) -> dict:
    row = {
        "log_issue_size": float(np.log1p(req.issue_size)),
        "issue_price": float(req.issue_price),
        "log_qib": float(np.log1p(req.qib)),
        "log_hni": float(np.log1p(req.hni)),
        "log_rii": float(np.log1p(req.rii)),
        "log_total_sub": float(np.log1p(req.total_sub)),
        "qib_to_rii_ratio": float((req.qib + 0.1) / (req.rii + 0.1)),
        "inst_share": float(req.qib / (req.qib + req.hni + req.rii + 1e-6)),
        "nifty_30d_return": float(req.nifty_30d_return),
        "nifty_30d_vol": float(req.nifty_30d_vol),
        "india_vix": float(req.india_vix),
    }
    X_df = pd.DataFrame([row])[FEATURES]
    X_imp = tree_imputer.transform(X_df)

    tree_prob = float(tree_clf.predict_proba(X_imp)[0, 1])

    X_mlp = mlp_scaler.transform(X_df).astype(np.float32)
    with torch.no_grad():
        mlp_prob = float(torch.sigmoid(mlp_model(torch.from_numpy(X_mlp))).item())

    sv = compute_native_shap(X_imp)

    explanations = [
        {"feature": feat, "shap_value": round(float(val), 4), "raw_value": round(float(row[feat]), 3)}
        for feat, val in sorted(zip(FEATURES, sv), key=lambda item: abs(item[1]), reverse=True)
    ]

    warnings = []
    if req.qib < 5.0 and req.total_sub >= 15.0:
        warnings.append(
            "Retail/HNI Hype Trap: High total subscription with weak institutional QIB demand (<5x) historically produced sharp listing losses."
        )
    if req.india_vix >= 20.0:
        warnings.append("Elevated India VIX (>=20): Listing-day volatility risk is heightened.")

    if tree_prob >= 0.60 and not (req.qib < 5.0 and req.total_sub >= 15.0):
        verdict = "HIGH CONVICTION (>10% GAIN LIKELY)"
    elif tree_prob >= 0.45:
        verdict = "MODERATE / SELECTIVE"
    else:
        verdict = "SKIP / LOW EDGE"

    return {
        "ipo_name": req.ipo_name,
        "primary_model": TREE_NAME,
        "primary_probability": round(tree_prob, 4),
        "mlp_probability": round(mlp_prob, 4),
        "verdict": verdict,
        "warnings": warnings,
        "shap_explanations": explanations,
    }


def compute_strategy(df: pd.DataFrame, mask: pd.Series, label: str, lot_size: float) -> tuple[dict, list[float]]:
    selected = df[mask]
    n = int(len(selected))
    pnl_row = np.where(mask, lot_size * (df["listing_gain_pct"] / 100.0), 0.0)
    cum_pnl = np.cumsum(pnl_row).round(0).tolist()

    if n == 0:
        return (
            {
                "strategy": label,
                "ipos": 0,
                "hit_pos": 0.0,
                "hit_10": 0.0,
                "avg_gain": 0.0,
                "worst": 0.0,
                "total_profit": 0.0,
            },
            cum_pnl,
        )

    gains = selected["listing_gain_pct"]
    return (
        {
            "strategy": label,
            "ipos": n,
            "hit_pos": round(float((gains > 0).mean() * 100.0), 1),
            "hit_10": round(float((gains > 10).mean() * 100.0), 1),
            "avg_gain": round(float(gains.mean()), 2),
            "worst": round(float(gains.min()), 2),
            "total_profit": round(float(pnl_row.sum()), 0),
        },
        cum_pnl,
    )


@app.get("/api/backtest")
def get_backtest(
    model: str = Query(default="lgbm", pattern="^(logreg|rf|xgb|lgbm|mlp)$"),
    threshold: float = Query(default=0.55, ge=0.30, le=0.85),
    lot_size: float = Query(default=15000.0, ge=1000.0, le=500000.0),
    qib_guardrail: bool = Query(default=False),
) -> dict:
    df = TEST_PREDS.copy()
    prob_col = f"prob_{model}"

    all_mask = pd.Series(True, index=df.index)
    qib_mask = df["qib"] >= 10.0
    ml_mask = df[prob_col] >= threshold
    if qib_guardrail:
        ml_mask = ml_mask & (df["qib"] >= 5.0)

    ml_label = f"ML ({model.upper()} >= {threshold:.2f})" + (" + QIB>=5x" if qib_guardrail else "")

    all_stats, all_curve = compute_strategy(df, all_mask, "Apply to All IPOs", lot_size)
    qib_stats, qib_curve = compute_strategy(df, qib_mask, "Rule: QIB >= 10x", lot_size)
    ml_stats, ml_curve = compute_strategy(df, ml_mask, ml_label, lot_size)

    fps = (
        df[ml_mask & (df["listing_gain_pct"] < 0)]
        .sort_values("listing_gain_pct")
        .head(6)
        .apply(
            lambda r: {
                "date": str(r["date"]),
                "ipo_name": str(r["ipo_name"]),
                "qib": round(float(r["qib"]), 2),
                "total_sub": round(float(r["total_sub"]), 2),
                "prob": round(float(r[prob_col]) * 100.0, 1),
                "listing_gain_pct": round(float(r["listing_gain_pct"]), 2),
            },
            axis=1,
        )
        .tolist()
    )

    return {
        "period": f"{df['date'].iloc[0]} to {df['date'].iloc[-1]}",
        "total_ipos": int(len(df)),
        "dates": df["date"].astype(str).tolist(),
        "strategies": [all_stats, qib_stats, ml_stats],
        "curves": {
            "all": all_curve,
            "qib": qib_curve,
            "ml": ml_curve,
            "ml_label": ml_label,
        },
        "false_positives": fps,
        "benchmark": BENCHMARK["metrics"],
    }
