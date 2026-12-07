"""Technical indicators and local NSE screener calculations (no external TA dependency)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from data_loader import NSEDataLoader


def ema(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(span=length, adjust=False, min_periods=length).mean()


def sma(series: pd.Series, length: int) -> pd.Series:
    return series.rolling(window=length, min_periods=length).mean()


def bollinger_bands(
    close: pd.Series, length: int = 20, std_dev: float = 2.0
) -> pd.DataFrame:
    mid = sma(close, length)
    std = close.rolling(window=length, min_periods=length).std(ddof=0)
    upper = mid + std_dev * std
    lower = mid - std_dev * std
    return pd.DataFrame({"BB_Mid": mid, "BB_Upper": upper, "BB_Lower": lower})


def rsi(close: pd.Series, length: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    result = 100.0 - (100.0 / (1.0 + rs))
    # Handle flat/zero-loss edge cases cleanly
    result = result.where(avg_loss != 0.0, 100.0)
    result = result.where(~((avg_gain == 0.0) & (avg_loss == 0.0)), 50.0)
    return result


def macd(
    close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> pd.DataFrame:
    fast_ema = close.ewm(span=fast, adjust=False, min_periods=fast).mean()
    slow_ema = close.ewm(span=slow, adjust=False, min_periods=slow).mean()
    macd_line = fast_ema - slow_ema
    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    hist = macd_line - signal_line
    return pd.DataFrame({"MACD": macd_line, "MACD_Signal": signal_line, "MACD_Hist": hist})


def atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()


def compute_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of OHLCV DataFrame enriched with standard TA columns."""
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()
    close = out["close"]
    out["EMA 20"] = ema(close, 20)
    out["EMA 50"] = ema(close, 50)
    out["EMA 200"] = ema(close, 200)

    bb = bollinger_bands(close, 20, 2.0)
    out["BB Upper"] = bb["BB_Upper"]
    out["BB Mid"] = bb["BB_Mid"]
    out["BB Lower"] = bb["BB_Lower"]

    out["RSI 14"] = rsi(close, 14)

    m = macd(close, 12, 26, 9)
    out["MACD"] = m["MACD"]
    out["Signal"] = m["MACD_Signal"]
    out["Hist"] = m["MACD_Hist"]

    out["ATR 14"] = atr(out, 14)
    return out


def series_df(df: pd.DataFrame, col_name: str) -> pd.DataFrame:
    """Extract a two-column (`time`, `col_name`) DataFrame with NaNs dropped for lightweight-charts."""
    if df is None or df.empty or col_name not in df.columns:
        return pd.DataFrame(columns=["time", col_name])
    sub = df[["time", col_name]].dropna().copy()
    return sub


@dataclass
class ScreenerRow:
    symbol: str
    close: float
    chg_1d_pct: float
    rsi_14: Optional[float]
    vol_ratio: Optional[float]
    trend: str
    strategy_score: float = 0.0
    signal: str = "--"
    cached_tfs: int = 0


def scan_cached_nse(
    loader: NSEDataLoader,
    symbols: Optional[List[str]] = None,
    timeframe: str = "1D",
    signal_threshold: float = 5.0,
) -> List[ScreenerRow]:
    """Compute screener snapshot + strict >5.0 Top-Down Buy/Sell signal across cached NSE tickers."""
    from strategy import score_cached_top_down

    target_symbols = symbols if symbols is not None else loader.list_cached_symbols(timeframe)
    rows: List[ScreenerRow] = []

    for sym in target_symbols:
        df = loader.load_cached(sym, timeframe)
        if df.empty or len(df) < 2:
            continue

        last = df.iloc[-1]
        prev = df.iloc[-2]
        close_val = float(last["close"])
        prev_close = float(prev["close"])
        chg_pct = ((close_val - prev_close) / prev_close * 100.0) if prev_close else 0.0

        rsi_series = rsi(df["close"], 14)
        rsi_val = float(rsi_series.iloc[-1]) if pd.notna(rsi_series.iloc[-1]) else None

        avg_vol_20 = df["volume"].tail(20).mean()
        vol_ratio = (float(last["volume"]) / float(avg_vol_20)) if avg_vol_20 and avg_vol_20 > 0 else None

        e20 = ema(df["close"], 20).iloc[-1] if len(df) >= 20 else np.nan
        e50 = ema(df["close"], 50).iloc[-1] if len(df) >= 50 else np.nan

        if pd.notna(e20) and pd.notna(e50):
            if close_val > e20 > e50:
                trend = "BULL"
            elif close_val < e20 < e50:
                trend = "BEAR"
            elif close_val > e20:
                trend = "RECV"
            else:
                trend = "WEAK"
        else:
            trend = "N/A"

        strat_score, strat_signal, cached_tfs = score_cached_top_down(
            loader, sym, threshold=signal_threshold
        )

        rows.append(
            ScreenerRow(
                symbol=sym,
                close=close_val,
                chg_1d_pct=chg_pct,
                rsi_14=rsi_val,
                vol_ratio=vol_ratio,
                trend=trend,
                strategy_score=strat_score,
                signal=strat_signal,
                cached_tfs=cached_tfs,
            )
        )

    return rows
