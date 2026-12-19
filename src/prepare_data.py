from pathlib import Path
import re
import numpy as np
import pandas as pd
import yfinance as yf


RAW_PATH = Path("data/raw/indian_ipo_raw.csv")
OUT_DIR = Path("data/processed")

COLUMN_ALIASES = {
    "date": ["date", "listing_date", "ipo_date"],
    "ipo_name": ["ipo_name", "company_name", "ipo", "name", "company"],
    "issue_size": ["issue_size", "issue_size_crores", "issue_size_in_crores", "issue_size_cr", "issue_size_in_cr", "ipo_size"],
    "issue_price": ["issue_price", "offer_price", "ipo_price"],
    "qib": ["qib", "subscription_qib", "qib_sub"],
    "hni": ["hni", "nii", "subscription_hni", "subscription_nii", "hni_sub"],
    "rii": ["rii", "retail", "subscription_rii", "rii_sub"],
    "total_sub": ["total", "subscription_total", "total_subscription", "subscription", "total_sub"],
    "listing_gain_pct": [
        "listing_gains",
        "listing_gains_percent",
        "listing_gain",
        "listing_gain_pct",
        "listing_percentage",
        "listing_gains_in_percent",
    ],
}


def normalize_col(name: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", name.strip().lower())
    return cleaned.strip("_")


def map_columns(df: pd.DataFrame) -> pd.DataFrame:
    normalized = {normalize_col(c): c for c in df.columns}
    rename_map = {}

    for target, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in normalized:
                rename_map[normalized[alias]] = target
                break

    missing = [k for k in COLUMN_ALIASES if k not in rename_map.values()]
    if missing:
        raise ValueError(
            f"Missing columns {missing}. Found columns: {list(df.columns)}"
        )

    return df.rename(columns=rename_map)[list(COLUMN_ALIASES.keys())].copy()


def to_numeric_series(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype(str)
        .str.replace(r"[,%₹xX\s]", "", regex=True)
        .replace({"": np.nan, "nan": np.nan, "None": np.nan, "-": np.nan})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def fetch_market_context(start_date: str, end_date: str) -> pd.DataFrame:
    nifty = yf.download("^NSEI", start=start_date, end=end_date, progress=False)
    vix = yf.download("^INDIAVIX", start=start_date, end=end_date, progress=False)

    def extract_close(frame: pd.DataFrame, col_name: str) -> pd.DataFrame:
        close = frame["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        out = close.dropna().to_frame(name=col_name)
        out.index = pd.to_datetime(out.index).tz_localize(None)
        return out

    nifty_df = extract_close(nifty, "nifty_close")
    nifty_df["nifty_30d_return"] = nifty_df["nifty_close"].pct_change(21) * 100.0
    nifty_df["nifty_30d_vol"] = (
        nifty_df["nifty_close"].pct_change().rolling(21).std() * np.sqrt(252) * 100.0
    )

    vix_df = extract_close(vix, "india_vix")

    market = nifty_df.join(vix_df, how="outer").sort_index().ffill().reset_index()
    market = market.rename(columns={"index": "date", "Date": "date"})
    market["date"] = pd.to_datetime(market["date"]).astype("datetime64[ns]")
    return market[["date", "nifty_30d_return", "nifty_30d_vol", "india_vix"]]


def build_dataset() -> None:
    if not RAW_PATH.exists():
        raise FileNotFoundError(
            f"Place the Kaggle CSV at {RAW_PATH} before running this script."
        )

    raw = pd.read_csv(RAW_PATH)
    df = map_columns(raw)

    df["date"] = pd.to_datetime(df["date"], dayfirst=False, errors="coerce").astype(
        "datetime64[ns]"
    )
    numeric_cols = ["issue_size", "issue_price", "qib", "hni", "rii", "total_sub", "listing_gain_pct"]
    for col in numeric_cols:
        df[col] = to_numeric_series(df[col])

    df = df.dropna(subset=["date", "issue_size", "issue_price", "total_sub", "listing_gain_pct"])
    df = df.sort_values("date").reset_index(drop=True)

    for col in ["qib", "hni", "rii"]:
        df[col] = df[col].fillna(0.0).clip(lower=0.0)

    df["issue_size"] = df["issue_size"].clip(lower=1.0)
    df["total_sub"] = df["total_sub"].clip(lower=0.0)

    start_str = (df["date"].min() - pd.Timedelta(days=60)).strftime("%Y-%m-%d")
    end_str = (df["date"].max() + pd.Timedelta(days=5)).strftime("%Y-%m-%d")
    market = fetch_market_context(start_str, end_str)

    df["asof_date"] = df["date"] - pd.Timedelta(days=2)
    enriched = pd.merge_asof(
        df.sort_values("asof_date"),
        market.sort_values("date"),
        left_on="asof_date",
        right_on="date",
        direction="backward",
        suffixes=("", "_mkt"),
    ).drop(columns=["asof_date", "date_mkt"])

    enriched["log_issue_size"] = np.log1p(enriched["issue_size"])
    enriched["log_qib"] = np.log1p(enriched["qib"])
    enriched["log_hni"] = np.log1p(enriched["hni"])
    enriched["log_rii"] = np.log1p(enriched["rii"])
    enriched["log_total_sub"] = np.log1p(enriched["total_sub"])
    enriched["qib_to_rii_ratio"] = (enriched["qib"] + 0.1) / (enriched["rii"] + 0.1)
    enriched["inst_share"] = enriched["qib"] / (enriched["qib"] + enriched["hni"] + enriched["rii"] + 1e-6)
    enriched["target_gain_10pct"] = (enriched["listing_gain_pct"] > 10.0).astype(int)

    enriched = enriched.dropna(subset=["nifty_30d_return", "india_vix"]).sort_values("date").reset_index(drop=True)

    n = len(enriched)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    train_df = enriched.iloc[:train_end]
    val_df = enriched.iloc[train_end:val_end]
    test_df = enriched.iloc[val_end:]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    enriched.to_csv(OUT_DIR / "ipo_enriched_all.csv", index=False)
    train_df.to_csv(OUT_DIR / "train.csv", index=False)
    val_df.to_csv(OUT_DIR / "val.csv", index=False)
    test_df.to_csv(OUT_DIR / "test.csv", index=False)

    print(f"Total clean IPOs: {n}")
    print(f"Train : {len(train_df)} ({train_df['date'].min().date()} to {train_df['date'].max().date()})")
    print(f"Val   : {len(val_df)} ({val_df['date'].min().date()} to {val_df['date'].max().date()})")
    print(f"Test  : {len(test_df)} ({test_df['date'].min().date()} to {test_df['date'].max().date()})")
    print(f"Positive rate (gain > 10%): {enriched['target_gain_10pct'].mean():.2%}")


if __name__ == "__main__":
    build_dataset()
