"""Smart incremental 5-TF OHLCV sync CLI for all active NSEKE tickers in nse_data.db.

Usage:
    python precache_nse.py                    # Sync all missing/stale active NSE series (fast incremental)
    python precache_nse.py --no-cooldown      # Ignore recent sync cooldown and re-check any behind-date series
    python precache_nse.py --tickers SCOM,KCB # Sync specific tickers across all 5 timeframes
    python precache_nse.py --force            # Force refresh all 5 TFs for target tickers
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import List, Optional

from data_loader import (
    DEFAULT_FETCH_BARS,
    NSE_WATCHLIST,
    SUSPENDED_SYMBOLS,
    TIMEFRAMES,
    NSEDataLoader,
    latest_expected_nse_session_date,
)
from strategy import score_cached_top_down


def main() -> None:
    parser = argparse.ArgumentParser(description="Smart 5-TF NSEKE OHLCV incremental sync.")
    parser.add_argument(
        "--tickers",
        type=str,
        default="",
        help="Comma-separated list of tickers to sync (default: all active DB + watchlist tickers).",
    )
    parser.add_argument(
        "--tfs",
        type=str,
        default="1W,1D,4H,2H,1H",
        help="Comma-separated timeframes to sync (default: 1W,1D,4H,2H,1H).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force incremental refresh even if series looks fresh.",
    )
    parser.add_argument(
        "--no-cooldown",
        action="store_true",
        help="Re-check series behind expected session date even if recently synced.",
    )
    parser.add_argument(
        "--pause",
        type=float,
        default=0.2,
        help="Delay in seconds between TradingView requests (default: 0.2).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce per-series console output.",
    )
    args = parser.parse_args()

    loader = NSEDataLoader()
    tfs = [t.strip().upper() for t in args.tfs.split(",") if t.strip()]
    for tf in tfs:
        if tf not in TIMEFRAMES:
            print(f"Unsupported timeframe: {tf}. Valid: {list(TIMEFRAMES)}", file=sys.stderr)
            sys.exit(2)

    symbols: Optional[List[str]] = None
    if args.tickers.strip():
        symbols = [
            s.strip().upper()
            for s in args.tickers.split(",")
            if s.strip() and s.strip().upper() not in SUSPENDED_SYMBOLS
        ]

    expected_day = latest_expected_nse_session_date()
    t0 = time.time()

    if args.force:
        target_syms = symbols or sorted(
            (set(loader.list_cached_symbols("1D")) | set(NSE_WATCHLIST)) - SUSPENDED_SYMBOLS
        )
        total = len(target_syms) * len(tfs)
        print(f"Force-syncing {len(target_syms)} tickers x {len(tfs)} TFs ({total} series) | expected session <= {expected_day}")
        done = 0
        updated = 0
        failed: List[str] = []
        for sym in target_syms:
            for tf in tfs:
                done += 1
                df = loader.refresh(sym, tf, n_bars=DEFAULT_FETCH_BARS, incremental=True)
                n = len(df)
                last_dt = str(df["time"].iloc[-1])[:10] if n > 0 else "EMPTY"
                if n > 0:
                    updated += 1
                else:
                    failed.append(f"{sym}:{tf}")
                if not args.quiet:
                    print(f"  [{done:>3}/{total}] {sym:<6} {tf:<2} -> {n:>4} bars (last={last_dt})", flush=True)
                if args.pause > 0 and done < total:
                    time.sleep(args.pause)
        summary = {"checked_stale": total, "updated": updated, "failed_count": len(failed), "failed": failed}
    else:
        stale_preview = loader.list_stale_series(
            symbols=symbols,
            timeframes=tfs,
            respect_cooldown=not args.no_cooldown,
        )
        print(
            f"NSE 5-TF Smart Sync | expected session: {expected_day} | "
            f"stale/missing series to sync: {len(stale_preview)}",
            flush=True,
        )

        def _on_prog(idx: int, total: int, sym: str, tf: str, n: int, last_dt: Optional[str]) -> None:
            if not args.quiet:
                print(
                    f"  [{idx:>3}/{total}] {sym:<6} {tf:<2} -> {n:>4} bars (last={last_dt or 'EMPTY'})",
                    flush=True,
                )

        summary = loader.sync_stale_series(
            symbols=symbols,
            timeframes=tfs,
            respect_cooldown=not args.no_cooldown,
            pause_sec=args.pause,
            progress_cb=_on_prog,
        )

    elapsed = time.time() - t0
    print(
        f"\nSync complete in {elapsed:.1f}s: "
        f"checked={summary['checked_stale']} | updated={summary['updated']} | failed={summary['failed_count']}",
        flush=True,
    )
    if summary["failed"]:
        print("Failed series:", ", ".join(summary["failed"][:25]), flush=True)

    if not args.quiet:
        print("\n=== LIVE NSE SCREENER SIGNALS (|score| > 5.0) ===")
        signals = []
        for sym in sorted(set(NSE_WATCHLIST) - SUSPENDED_SYMBOLS):
            sc, sig, tf_cnt = score_cached_top_down(loader, sym, threshold=5.0)
            if sig != "--":
                signals.append((sym, sc, sig, tf_cnt))
        signals.sort(key=lambda item: -abs(item[1]))
        for sym, sc, sig, tf_cnt in signals:
            print(f"  {sym:<6} -> {sig:<10} ({tf_cnt}/5 TFs)")


if __name__ == "__main__":
    main()
