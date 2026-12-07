"""CLI helper to pre-cache NSEKE tickers across all 5 timeframes into nse_data.db."""

from __future__ import annotations

import sys
import time

from data_loader import DEFAULT_FETCH_BARS, NSE_WATCHLIST, TIMEFRAMES, NSEDataLoader
from strategy import score_cached_top_down


def main() -> None:
    loader = NSEDataLoader()

    # Optional CLI arg: number of top tickers to cache across all 5 TFs (default: 29)
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 29
    targets = NSE_WATCHLIST[:limit]

    print(f"Pre-caching 5 timeframes (1W, 1D, 4H, 2H, 1H) for top {len(targets)} NSE stocks...")
    for idx, sym in enumerate(targets, start=1):
        fetched_any = False
        for tf in TIMEFRAMES:
            if loader.get_sync_info(sym, tf) is None:
                df, _ = loader.get_ohlcv(sym, tf, n_bars=DEFAULT_FETCH_BARS, force_refresh=False)
                fetched_any = True
                time.sleep(0.2)
        if fetched_any:
            sc, sig, tfs = score_cached_top_down(loader, sym, threshold=5.0)
            print(f"  [{idx:>2}/{len(targets)}] {sym:<6} cached ({tfs}/5 TFs) -> score {sc:+.1f} | {sig}")

    print("\n=== LIVE NSE SCREENER SIGNALS (|score| > 5.0) ===")
    signals = []
    for sym in NSE_WATCHLIST:
        sc, sig, tfs = score_cached_top_down(loader, sym, threshold=5.0)
        if sig != "--":
            signals.append((sym, sc, sig, tfs))

    signals.sort(key=lambda item: -abs(item[1]))
    for sym, sc, sig, tfs in signals:
        print(f"  {sym:<6} -> {sig:<10} ({tfs}/5 TFs)")

    cached_1d = len(loader.list_cached_symbols("1D"))
    print(f"\nTotal stocks with 1D cached: {cached_1d}/{len(NSE_WATCHLIST)} | Active >5.0 signals: {len(signals)}")


if __name__ == "__main__":
    main()
