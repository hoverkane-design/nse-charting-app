"""End-to-end verification + ~2500-bar SQLite pre-cache for NSE Pro Charting Terminal."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
from lightweight_charts.abstract import SeriesCommon

from data_loader import CORE_TICKERS, DEFAULT_FETCH_BARS, TIMEFRAMES, NSEDataLoader
from drawing_store import DrawingStore
from indicators import compute_all_indicators, scan_cached_nse
from strategy import analyze_timeframe_df, generate_strategy_overlay, run_top_down_analysis

PRECACHE_TICKERS = CORE_TICKERS + ["EQTY", "KCB", "COOP", "ABSA", "EABL"]


def test_deep_cache_and_all_timeframes() -> None:
    print("[1/5] Pre-caching ~2,500 bars for NSE stocks & all 5 strategy timeframes...")
    loader = NSEDataLoader()

    # Backfill SCOM across all 5 timeframes (1W, 1D, 4H, 2H, 1H)
    for tf in TIMEFRAMES:
        df = loader.refresh("SCOM", tf, n_bars=DEFAULT_FETCH_BARS, incremental=True)
        assert not df.empty, f"Expected non-empty DataFrame for SCOM {tf}"
        assert str(df["time"].dtype) == "datetime64[ns]", f"Unexpected dtype: {df['time'].dtype}"
        epoch_last = int(df["time"].astype("int64").iloc[-1] // 10**9)
        assert epoch_last > 1_420_070_400, f"Bad epoch timestamp {epoch_last}"
        print(f"   SCOM {tf:<2}: {len(df):>4} bars | {df['time'].iloc[0].date()} -> {df['time'].iloc[-1]} | close={df['close'].iloc[-1]:.2f}")

    # Backfill daily bars (~2500) for core + major liquid NSE counters
    counts = loader.refresh_watchlist(PRECACHE_TICKERS, timeframe="1D", n_bars=DEFAULT_FETCH_BARS, only_missing=False)
    print(f"   Daily bars cached in nse_data.db: {counts}")
    for sym in CORE_TICKERS:
        assert counts.get(sym, 0) > 0, f"Missing daily bars for {sym}"


def test_lightweight_charts_formatter() -> None:
    print("[2/5] Testing lightweight-charts SeriesCommon._df_datetime_format compatibility...")
    loader = NSEDataLoader()
    df = loader.load_cached("SCOM", "1D")
    dummy = SeriesCommon.__new__(SeriesCommon)
    dummy._interval = 1
    dummy.offset = 0
    formatted = dummy._df_datetime_format(df)
    last_ts = int(formatted["time"].iloc[-1])
    assert last_ts > 1_700_000_000, f"Formatted timestamp out of range: {last_ts}"
    print(f"   Formatted latest epoch: {last_ts} ({pd.to_datetime(last_ts, unit='s')})")


def test_indicators_and_screener() -> None:
    print("[3/5] Testing indicators & NSE screener...")
    loader = NSEDataLoader()
    df = loader.load_cached("SCOM", "1D")
    enriched = compute_all_indicators(df)
    for col in ["EMA 20", "EMA 50", "EMA 200", "BB Upper", "RSI 14", "MACD", "Signal", "Hist", "ATR 14"]:
        assert col in enriched.columns and enriched[col].dropna().shape[0] > 0

    rows = scan_cached_nse(loader, symbols=PRECACHE_TICKERS, timeframe="1D")
    for r in rows:
        print(f"   {r.symbol:<5} KES {r.close:>7.2f}  1D: {r.chg_1d_pct:+6.2f}%  RSI: {r.rsi_14:5.1f}  Trend: {r.trend}")


def test_top_down_strategy_and_auto_lines() -> None:
    print("[4/5] Testing Top-Down Strategy Interpreter (1W->1D->4H->2H->1H) & Auto-Drawings...")
    loader = NSEDataLoader()
    report, analyses = run_top_down_analysis(loader, "SCOM")
    assert report["bias"] in ("BUY", "SELL", "NEUTRAL")
    assert len(report["rows"]) == 5
    assert len(report["pairs"]) == 4

    print(f"   Overall SCOM Bias: {report['bias']} ({report['confidence']}) | {report['headline']}")
    for row in report["rows"]:
        print(f"     {row['tf']:<7} ({row['code']:<2}): {row['structure']:<8} PB={row['pullback']:<3} -> {row['state_label']} ({row['bars']} bars)")

    df_1d = loader.load_cached("SCOM", "1D")
    drawings, markers = generate_strategy_overlay(df_1d, "1D", analyses["Daily"])
    assert len(drawings) > 0, "Expected auto-generated strategy drawings"
    assert len(markers) > 0, "Expected HH/HL/LH/LL swing markers"
    assert all(d["options"].get("strategy") is True for d in drawings)
    print(f"   Auto-generated {len(drawings)} strategy drawings + {len(markers)} swing markers for SCOM 1D")


def test_drawing_store_with_tv_properties() -> None:
    print("[5/5] Testing DrawingStore (custom name, thickness, color, >35 drawings)...")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "drawings.json"
        store = DrawingStore(path)

        sample_drawings = [
            {
                "type": "HorizontalLine",
                "points": [{"time": None, "logical": 100, "price": 32.50 + i * 0.1}],
                "options": {
                    "lineColor": "#26a69a",
                    "width": (i % 5) + 1,
                    "lineStyle": i % 3,
                    "text": f"Level {i + 1}",
                },
            }
            for i in range(45)
        ]
        store.set_drawings("SCOM", sample_drawings)

        reloaded = DrawingStore(path)
        assert reloaded.count("SCOM") == 45
        first = reloaded.get("SCOM")[0]
        assert first["options"]["text"] == "Level 1"
        assert first["options"]["width"] == 1
        assert first["options"]["lineColor"] == "#26a69a"

        loader = NSEDataLoader()
        df = loader.load_cached("SCOM", "1D")
        last_close = float(df["close"].iloc[-1])
        reloaded.set_drawings(
            "SCOM",
            [
                {
                    "type": "HorizontalLine",
                    "points": [{"time": None, "logical": 100, "price": last_close}],
                    "options": {"lineColor": "#ef5350", "width": 3, "lineStyle": 0, "text": "Key Support"},
                }
            ],
        )
        alerts = reloaded.check_horizontal_alerts("SCOM", df)
        assert alerts and "Key Support" in alerts[0], f"Expected named alert, got {alerts}"
        print(f"   45 custom drawings persisted & reloaded; named alert triggered: {alerts}")


def main() -> None:
    test_deep_cache_and_all_timeframes()
    test_lightweight_charts_formatter()
    test_indicators_and_screener()
    test_top_down_strategy_and_auto_lines()
    test_drawing_store_with_tv_properties()
    print("\nALL 5 VERIFICATION SUITES PASSED!")


if __name__ == "__main__":
    main()
