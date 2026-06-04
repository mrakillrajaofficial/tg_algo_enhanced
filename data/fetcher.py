"""
data/fetcher.py  — v3
Key fix: cache TTL reduced to 5s so yfinance prices update frequently
         enough to give real indicator movement between decision ticks.
"""

import logging
import time
from typing import Dict

import numpy as np
import pandas as pd

log = logging.getLogger("data.fetcher")
_yf_log = logging.getLogger("yfinance")

try:
    import yfinance as yf
    _YF_AVAILABLE = True
except ImportError:
    log.warning("yfinance not installed — using synthetic data")
    _YF_AVAILABLE = False

_TF_TO_YF_INTERVAL = {
    "M1": "1m", "M5": "5m", "M15": "15m", "M30": "30m",
    "H1": "1h", "H4": "4h", "D1":  "1d",
    5: "1m", 15: "1m", 30: "1m", 60: "1m",
}
_TF_TO_YF_PERIOD = {
    "1m": "1d", "5m": "5d", "15m": "60d",
    "30m": "60d", "1h": "730d", "4h": "730d", "1d": "5y",
}
_SYMBOL_MAP = {
    "EURUSD": "EURUSD=X",   "GBPUSD": "GBPUSD=X",
    "USDJPY": "USDJPY=X",   "AUDUSD": "AUDUSD=X",
    "USDCAD": "USDCAD=X",   "NZDUSD": "NZDUSD=X",
    "EURGBP": "EURGBP=X",   "BTCUSD": "BTC-USD",
    "ETHUSD": "ETH-USD",    "LTCUSD": "LTC-USD",
    "EUR/USD": "EURUSD=X",  "GBP/USD": "GBPUSD=X",
    "USD/JPY": "USDJPY=X",  "AUD/USD": "AUDUSD=X",
    "USD/CAD": "USDCAD=X",  "NZD/USD": "NZDUSD=X",
    "EUR/GBP": "EURGBP=X",  "BTC/USD": "BTC-USD",
    "ETH/USD": "ETH-USD",   "LTC/USD": "LTC-USD",
    "EURUSD-OTC": "EURUSD=X", "EUR/USD OTC": "EURUSD=X",
    "GBPUSD-OTC": "GBPUSD=X", "GBP/USD OTC": "GBPUSD=X",
    "USDJPY-OTC": "USDJPY=X", "USD/JPY OTC": "USDJPY=X",
    "AUDUSD-OTC": "AUDUSD=X", "AUD/USD OTC": "AUDUSD=X",
    "EURGBP-OTC": "EURGBP=X", "EUR/GBP OTC": "EURGBP=X",
    "USDCAD-OTC": "USDCAD=X", "USD/CAD OTC": "USDCAD=X",
    "NZDUSD-OTC": "NZDUSD=X", "NZD/USD OTC": "NZDUSD=X",
    "BTCUSD-OTC": "BTC-USD",  "BTC/USD OTC": "BTC-USD",
    "ETHUSD-OTC": "ETH-USD",  "ETH/USD OTC": "ETH-USD",
    "LTCUSD-OTC": "LTC-USD",  "LTC/USD OTC": "LTC-USD",
}

# ── Cache: 5-second TTL so indicators see real movement ──────────
_cache: Dict[str, tuple] = {}
_CACHE_TTL = 5.0          # was 30 — this was the root cause of flat candles
_yf_failures: Dict[str, float] = {}
_YF_FAILURE_COOLDOWN = 60.0


def _yf_symbol(asset: str) -> str:
    return _SYMBOL_MAP.get(asset, _SYMBOL_MAP.get(asset.upper(), asset + "=X"))


def _fetch_yfinance_history(symbol: str, yf_period: str, yf_interval: str) -> pd.DataFrame:
    """
    yfinance logs "possibly delisted" at ERROR for temporary empty FX/OTC
    responses. Keep that noise out of the app logs and let fetch_candles use
    the existing synthetic fallback.
    """
    old_level = _yf_log.level
    try:
        _yf_log.setLevel(max(old_level, logging.CRITICAL))
        return yf.Ticker(symbol).history(period=yf_period, interval=yf_interval)
    finally:
        _yf_log.setLevel(old_level)


def _compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    c = df["close"]
    df["ema9"]  = c.ewm(span=9,  adjust=False).mean()
    df["ema21"] = c.ewm(span=21, adjust=False).mean()
    df["ema50"] = c.ewm(span=50, adjust=False).mean()

    delta = c.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rs    = gain / loss.replace(0, np.nan)
    df["rsi"] = 100 - 100 / (1 + rs)

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    df["macd"]        = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"]   = df["macd"] - df["macd_signal"]

    roll20 = c.rolling(20)
    df["bb_mid"]   = roll20.mean()
    df["bb_upper"] = df["bb_mid"] + 2 * roll20.std()
    df["bb_lower"] = df["bb_mid"] - 2 * roll20.std()

    lo14 = df["low"].rolling(14).min()
    hi14 = df["high"].rolling(14).max()
    df["stoch_k"] = 100 * (c - lo14) / (hi14 - lo14 + 1e-12)
    df["stoch_d"] = df["stoch_k"].rolling(3).mean()

    prev_c = c.shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_c).abs(),
        (df["low"]  - prev_c).abs(),
    ], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()
    return df


def fetch_candles(asset: str, timeframe: str = "M1", n: int = 200) -> pd.DataFrame:
    """
    Fetch n candles for asset at timeframe.
    Now uses 5-second cache TTL (was 30s) so live indicators see real movement.
    """
    cache_key = f"{asset}_{timeframe}_{n}"
    cached = _cache.get(cache_key)
    if cached and (time.time() - cached[1]) < _CACHE_TTL:
        return cached[0]

    yf_interval = _TF_TO_YF_INTERVAL.get(timeframe, "1m")
    yf_period   = _TF_TO_YF_PERIOD.get(yf_interval, "1d")
    symbol      = _yf_symbol(asset)
    yf_key      = f"{symbol}_{yf_period}_{yf_interval}"

    if _YF_AVAILABLE:
        try:
            failed_at = _yf_failures.get(yf_key, 0.0)
            if failed_at and (time.time() - failed_at) < _YF_FAILURE_COOLDOWN:
                raw = _synthetic(n)
            else:
                raw = _fetch_yfinance_history(symbol, yf_period, yf_interval)
                if raw.empty:
                    _yf_failures[yf_key] = time.time()
                    log.warning(
                        "No yfinance candles for %s (%s/%s) — using synthetic fallback",
                        symbol, yf_period, yf_interval,
                    )
                    raw = _synthetic(n)
                else:
                    _yf_failures.pop(yf_key, None)
                    raw = raw.rename(columns={
                        "Open": "open", "High": "high",
                        "Low": "low", "Close": "close", "Volume": "volume",
                    })[["open", "high", "low", "close", "volume"]].tail(n)
        except Exception as e:
            log.error(f"yfinance error for {symbol}: {e}")
            raw = _synthetic(n)
    else:
        raw = _synthetic(n)

    raw = raw.dropna(subset=["close"])
    raw = _compute_indicators(raw)
    _cache[cache_key] = (raw, time.time())
    return raw


def fetch_multi_timeframe(asset: str, timeframes=None) -> Dict[str, pd.DataFrame]:
    if timeframes is None:
        timeframes = ["M1", "M5", "M15", "H1"]
    return {tf: fetch_candles(asset, tf, n=200) for tf in timeframes}


def _synthetic(n: int) -> pd.DataFrame:
    base   = 1.1000
    closes = [base]
    for _ in range(n - 1):
        closes.append(closes[-1] * (1 + np.random.normal(0, 0.0005)))
    closes = np.array(closes)
    noise  = np.abs(np.random.normal(0, 0.0002, n))
    return pd.DataFrame({
        "open":   closes * (1 - noise / 2),
        "high":   closes * (1 + noise),
        "low":    closes * (1 - noise),
        "close":  closes,
        "volume": np.random.randint(100, 10000, n).astype(float),
    })
