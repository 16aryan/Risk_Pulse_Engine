from pathlib import Path
from typing import Iterable, Literal, Tuple
import numpy as np
import pandas as pd
import requests
import yfinance as yf

DATA_DIR = Path("data")
DEFAULT_TICKERS: Tuple[str, ...] = ("BTC-USD", "ETH-USD", "SOL-USD")


def compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    """Compute Wilder-style simple moving RSI in [0, 100]."""
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(~((loss == 0) & (gain > 0)), 100.0)
    return rsi.fillna(50.0)


def fetch_market_data(ticker: str = "BTC-USD", period: str = "6mo", interval: str = "1h") -> pd.DataFrame:
    """Download OHLCV bars from Yahoo Finance and engineer lag/volatility/momentum features."""
    df = yf.download(ticker, period=period, interval=interval, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    if df.empty:
        raise ValueError(f"No market data returned by yfinance for '{ticker}'.")

    df = df.reset_index()
    time_col = "Datetime" if "Datetime" in df.columns else "Date"
    df["timestamp"] = pd.to_datetime(df[time_col], utc=True).dt.floor("h")
    df["asset_symbol"] = ticker
    df["close"] = df["Close"].astype(float)
    df["volume"] = df["Volume"].astype(float)

    df["return_1h"] = df["close"].pct_change()
    df["target_return"] = df["return_1h"].shift(-1)
    df["rolling_volatility_24h"] = df["return_1h"].rolling(24).std()
    df["momentum_rsi_14"] = compute_rsi(df["close"], window=14)

    vol_mean = df["volume"].rolling(24).mean()
    vol_std = df["volume"].rolling(24).std().replace(0, np.nan)
    df["volume_zscore"] = ((df["volume"] - vol_mean) / vol_std).fillna(0.0)

    return df[
        [
            "timestamp",
            "asset_symbol",
            "close",
            "rolling_volatility_24h",
            "momentum_rsi_14",
            "volume_zscore",
            "target_return",
        ]
    ]


def fetch_weather_shocks(lat: float = -33.8688, lon: float = 151.2093, past_days: int = 90) -> pd.DataFrame:
    """Fetch hourly Sydney meteorological series from Open-Meteo and apply WHI shock thresholds."""
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "wind_gusts_10m,precipitation",
        "past_days": past_days,
        "timezone": "UTC",
    }
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    hourly = resp.json()["hourly"]

    wdf = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(pd.Series(hourly["time"]), utc=True).dt.floor("h"),
            "wind_gusts_10m": pd.Series(hourly["wind_gusts_10m"], dtype=float),
            "precipitation": pd.Series(hourly["precipitation"], dtype=float),
        }
    )

    # Binary WHI-style extreme thresholds adapted from UTS 36120 AT2
    wdf["extreme_gust_or_infra_flag"] = (wdf["wind_gusts_10m"] >= 50.0).astype(int)
    wdf["extreme_precip_or_supply_flag"] = (wdf["precipitation"] >= 10.0).astype(int)
    return wdf[["timestamp", "extreme_gust_or_infra_flag", "extreme_precip_or_supply_flag"]]


def fetch_latest_vix(period: str = "1mo") -> float | None:
    """Fetch the latest available CBOE Volatility Index (^VIX) close."""
    try:
        vix_df = yf.download("^VIX", period=period, interval="1d", progress=False)
        if isinstance(vix_df.columns, pd.MultiIndex):
            vix_df.columns = vix_df.columns.get_level_values(0)
        if not vix_df.empty and "Close" in vix_df.columns:
            return round(float(vix_df["Close"].dropna().iloc[-1]), 2)
    except Exception:
        return None
    return None


def fetch_latest_snapshot(
    ticker: str = "BTC-USD",
    shock_mode: Literal["whi", "macro"] = "whi",
) -> dict:
    """Fetch the latest hourly market features plus either WHI weather or macro stress shock flags."""
    market_df = fetch_market_data(ticker=ticker, period="5d", interval="1h")
    feature_cols = [
        "timestamp",
        "asset_symbol",
        "close",
        "rolling_volatility_24h",
        "momentum_rsi_14",
        "volume_zscore",
    ]
    latest_market = market_df[feature_cols].dropna().reset_index(drop=True)
    if latest_market.empty:
        raise ValueError(f"Unable to assemble live feature snapshot for '{ticker}'.")

    vix_close = fetch_latest_vix()
    if shock_mode == "macro":
        row = latest_market.iloc[-1]
        vol_val = float(row["rolling_volatility_24h"])
        vol_z = float(row["volume_zscore"])
        infra_flag = int((vix_close is not None and vix_close >= 25.0) or vol_val >= 0.025)
        supply_flag = int(abs(vol_z) >= 2.5)
    else:
        weather_df = fetch_weather_shocks(past_days=3)
        merged = pd.merge(latest_market, weather_df, on="timestamp", how="left").ffill().fillna(0)
        row = merged.iloc[-1]
        infra_flag = int(row["extreme_gust_or_infra_flag"])
        supply_flag = int(row["extreme_precip_or_supply_flag"])

    return {
        "timestamp": str(row["timestamp"]),
        "shock_mode": shock_mode,
        "vix_close": vix_close,
        "asset_symbol": ticker,
        "close_lag_1": round(float(row["close"]), 2),
        "rolling_volatility_24h": round(float(row["rolling_volatility_24h"]), 4),
        "momentum_rsi_14": round(float(row["momentum_rsi_14"]), 2),
        "volume_zscore": round(float(row["volume_zscore"]), 2),
        "extreme_gust_or_infra_flag": infra_flag,
        "extreme_precip_or_supply_flag": supply_flag,
    }


def build_real_dataset(tickers: Iterable[str] = DEFAULT_TICKERS) -> Path:
    """Pool hourly market series across multiple assets, merge weather shocks, and save chronologically."""
    DATA_DIR.mkdir(exist_ok=True)
    weather_df = fetch_weather_shocks()

    frames = []
    for ticker in tickers:
        market_df = fetch_market_data(ticker=ticker)
        merged = pd.merge(market_df, weather_df, on="timestamp", how="inner").dropna()
        frames.append(merged)

    combined = pd.concat(frames, ignore_index=True).sort_values(["timestamp", "asset_symbol"]).reset_index(drop=True)
    out_path = DATA_DIR / "real_training_data.csv"
    combined.to_csv(out_path, index=False)
    print(f"Saved {len(combined)} real rows across {list(tickers)} to {out_path}")
    return out_path


if __name__ == "__main__":
    build_real_dataset()
