import platform
import lightgbm as lgb
import numpy as np
import torch
import xgboost as xgb


def main() -> None:
    print(f"Architecture : {platform.machine()}")
    print(f"Python       : {platform.python_version()}")
    print(f"PyTorch      : {torch.__version__}")
    print(f"MPS Available: {torch.backends.mps.is_available()}")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tensor = torch.ones((2, 2), dtype=torch.float32, device=device)
    print(f"Tensor Device: {tensor.device} | Dtype: {tensor.dtype}")

    X = np.random.randn(200, 5).astype(np.float32)
    y = (X[:, 0] > 0).astype(int)

    xgb.XGBClassifier(n_estimators=10, eval_metric="logloss").fit(X, y)
    lgb.LGBMClassifier(n_estimators=10, verbose=-1).fit(X, y)
    print("XGBoost + LightGBM OpenMP check: OK")


if __name__ == "__main__":
    main()
