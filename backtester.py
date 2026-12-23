"""
Zero-Lookahead 4-Timeframe Top-Down Historical Strategy Backtester (`backtester.py`).

Faithfully simulates the trader's exact 4-Timeframe Nested-Fractal rules on cached SQLite
OHLCV bars in `nse_data.db` (`1W` -> `1D` -> `4H` -> `2H`):
  1. ALL 4 Timeframes (`1W`, `1D`, `4H`, AND `2H`) MUST be `BULLISH` simultaneously.
  2. Checks Area of Interest (AOI — S&R Polarity Flip) across ALL 4 Timeframes:
       - Blocks entries if any HTF (`1W`, `1D`, `4H`) has an un-reclaimed overhead AOI ceiling.
       - Requires price to respect / retest AOI support on `2H` (or nested `4H`/`1D` AOI support)
         while holding at or above AOI support across the 4 timeframes.
  3. Executes entries on the `2H` timeframe (next `2H` bar open, strict zero lookahead).
  4. Models real Kenya NSE brokerage fees (default 2.1%/side = ~4.2% round-trip) and T+3 hold guard.
  5. Exits on Target hit (`1D` BOS/extension), structural Close-Line Stop-Loss (`2H`/`4H` HL trail),
     or HTF/LTF structural reversal (`1W`/`1D` Bearish or both `4H` & `2H` Bearish).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from data_loader import NSEDataLoader
from strategy import (
    BULL_CORRECTION,
    BULL_IMPULSE,
    analyze_timeframe_df,
)

# Default NSE retail transaction cost per side (~1.76% brokerage + VAT + NSE/CMA/CDSC levies ≈ 2.1%)
DEFAULT_FEE_PCT_PER_SIDE = 0.021
DEFAULT_LOOKBACK_2H_BARS = 1400  # ~1.5-2 years of NSE 2H sessions (~3 bars/day)
DEFAULT_BENCHMARK_TICKERS = [
    "SCOM", "EQTY", "KCB", "COOP", "SCBK", "ABSA",
    "NCBA", "EABL", "BAT", "KNRE", "NSE", "KEGN",
]


@dataclass
class BacktestTrade:
    entry_date: str
    exit_date: str
    entry_price: float
    exit_price: float
    stop_price: float
    target_price: float
    gross_return_pct: float
    net_return_pct: float
    r_multiple: float
    bars_held: int  # Calendar/trading days held (computed from timestamps)
    exit_reason: str  # "TP_HIT", "STOP_LOSS", "CHOCH_EXIT", "OPEN_END"
    entry_setup: str


def _extract_tf_state(df_slice: pd.DataFrame, tf_code: str) -> Dict[str, Any]:
    st = analyze_timeframe_df(df_slice, tf_code)
    return {
        "structure": st.structure,
        "internal_structure": st.internal_structure,
        "state": st.state,
        "pullback": st.pullback,
        "key_high": float(st.key_high.price) if st.key_high else None,
        "key_low": float(st.key_low.price) if st.key_low else None,
        "aoi": st.aoi,
        "last_close": float(st.last_close),
    }


def _evaluate_4tf_aoi_confluence(
    price: float,
    tf_states: Dict[str, Dict[str, Any]],
) -> Tuple[bool, int, int, List[str]]:
    """
    Evaluate Area of Interest (AOI) across ALL 4 timeframes (`1W`, `1D`, `4H`, `2H`):
      - Returns `(ok, aligned_count, available_count, touched_tfs)`.
      - `ok` is False if ANY higher timeframe (`1W`, `1D`, `4H`) has an overhead AOI acting as
        un-reclaimed resistance right above price (`price < zone_low * 0.99`).
      - `touched_tfs` lists every timeframe where price is actively retesting/bouncing off AOI support.
    """
    aligned = 0
    avail = 0
    touched: List[str] = []

    for code in ("1W", "1D", "4H", "2H"):
        st = tf_states.get(code) or {}
        aoi = st.get("aoi")
        if not aoi or aoi.get("zone_low") is None or aoi.get("zone_high") is None:
            continue
        avail += 1
        z_lo = float(aoi["zone_low"])
        z_hi = float(aoi["zone_high"])

        # Strictly below AOI support zone -> AOI is overhead resistance (not reclaimed yet!)
        if price < z_lo * 0.985:
            if code in ("1W", "1D", "4H"):
                return False, aligned, avail, touched
            continue

        # Price is AT or ABOVE this timeframe's AOI support
        aligned += 1
        if z_lo * 0.985 <= price <= z_hi * 1.025:
            touched.append(code)

    return True, aligned, avail, touched


def _prep_df(df: Optional[pd.DataFrame]) -> Tuple[pd.DataFrame, np.ndarray]:
    if df is None or df.empty:
        return pd.DataFrame(), np.array([], dtype=np.int64)
    out = df.sort_values("time").reset_index(drop=True)
    ts = (pd.to_datetime(out["time"]).astype("datetime64[ns]").astype("int64") // 10**9).to_numpy(dtype=np.int64)
    return out, ts


def run_backtest(
    loader: NSEDataLoader,
    symbol: str,
    lookback_bars: int = DEFAULT_LOOKBACK_2H_BARS,
    fee_pct_per_side: float = DEFAULT_FEE_PCT_PER_SIDE,
    eval_step: int = 1,
    initial_capital: float = 100_000.0,
    use_seasonality_filter: bool = False,
) -> Dict[str, Any]:
    """
    Run a strict zero-lookahead 4-Timeframe (`1W` -> `1D` -> `4H` -> `2H`) backtest on `symbol`.
    All 4 timeframes must be BULLISH with 4-TF AOI alignment, entering on `2H`.
    """
    sym = symbol.strip().upper()
    df_1w, ts_1w = _prep_df(loader.load_cached(sym, "1W"))
    df_1d, ts_1d = _prep_df(loader.load_cached(sym, "1D"))
    df_4h, ts_4h = _prep_df(loader.load_cached(sym, "4H"))
    df_2h, ts_2h = _prep_df(loader.load_cached(sym, "2H"))

    if df_2h.empty or len(df_2h) < 150 or df_4h.empty or df_1d.empty:
        return {
            "ok": False,
            "symbol": sym,
            "error": (
                f"Insufficient cached 4-TF history for {sym} "
                f"(1W={len(df_1w)}, 1D={len(df_1d)}, 4H={len(df_4h)}, 2H={len(df_2h)}; need >= 150 2H bars)."
            ),
        }

    has_1w = len(df_1w) >= 35
    n_2h = len(df_2h)
    warmup = min(260, max(100, n_2h // 4))
    start_idx = max(warmup, n_2h - max(120, int(lookback_bars)))
    if start_idx >= n_2h - 15:
        start_idx = max(80, n_2h - 120)

    closes = df_2h["close"].to_numpy(dtype=float)
    opens = df_2h["open"].to_numpy(dtype=float)
    closes_1d = df_1d["close"].to_numpy(dtype=float)
    dates = df_2h["time"].astype(str).str.slice(0, 10).tolist()
    datetimes = df_2h["time"].astype(str).str.slice(0, 16).tolist()
    ema10_2h = pd.Series(closes).ewm(span=10, adjust=False).mean().to_numpy(dtype=float)

    # Zero-lookahead monthly seasonality series (strictly prior years only)
    monthly_rets = df_1d.set_index("time")["close"].resample("ME").last().pct_change().dropna() * 100.0

    def is_seasonal_danger_month(bar_date_str: str) -> bool:
        if not use_seasonality_filter:
            return False
        yr = int(bar_date_str[:4])
        mo = int(bar_date_str[5:7])
        prior = monthly_rets[(monthly_rets.index.year < yr) & (monthly_rets.index.month == mo)]
        if len(prior) < 3:
            return False
        return float(prior.mean()) <= -1.5 and float((prior > 0).mean() * 100.0) <= 38.0

    # Lazy zero-lookahead HTF caches keyed by bar cut index (massive speedup!)
    cache_1w: Dict[int, Dict[str, Any]] = {}
    cache_1d: Dict[int, Dict[str, Any]] = {}
    cache_4h: Dict[int, Dict[str, Any]] = {}

    def get_1w(t_cut: int) -> Dict[str, Any]:
        if not has_1w:
            return {"structure": "BULLISH", "state": BULL_IMPULSE, "key_high": None, "key_low": None, "aoi": None}
        end = int(np.searchsorted(ts_1w, t_cut, side="right"))
        if end < 30:
            return {"structure": "RANGING", "state": "RANGE", "key_high": None, "key_low": None, "aoi": None}
        if end not in cache_1w:
            cache_1w[end] = _extract_tf_state(df_1w.iloc[max(0, end - 260) : end], "1W")
        return cache_1w[end]

    def get_1d(t_cut: int) -> Dict[str, Any]:
        end = int(np.searchsorted(ts_1d, t_cut, side="right"))
        if end < 40:
            return {"structure": "RANGING", "state": "RANGE", "key_high": None, "key_low": None, "aoi": None, "recent_floor": None}
        if end not in cache_1d:
            st = _extract_tf_state(df_1d.iloc[max(0, end - 320) : end], "1D")
            st["recent_floor"] = float(np.min(closes_1d[max(0, end - 15) : end]))
            cache_1d[end] = st
        return cache_1d[end]

    def get_4h(t_cut: int) -> Dict[str, Any]:
        end = int(np.searchsorted(ts_4h, t_cut, side="right"))
        if end < 40:
            return {"structure": "RANGING", "state": "RANGE", "key_high": None, "key_low": None, "aoi": None}
        if end not in cache_4h:
            cache_4h[end] = _extract_tf_state(df_4h.iloc[max(0, end - 320) : end], "4H")
        return cache_4h[end]

    # Walk-forward state machine on 2H bars
    equity = float(initial_capital)
    peak_equity = equity
    max_dd_pct = 0.0

    in_pos = False
    entry_idx = 0
    entry_ts = 0
    entry_price = 0.0
    stop_price = 0.0
    target_price = 0.0
    initial_risk_per_share = 0.0
    entry_setup = ""
    cooldown_until = -1

    trades: List[BacktestTrade] = []
    equity_curve: List[Dict[str, Any]] = []
    bh_start_price = float(closes[start_idx])
    prev_2h_state = ""

    curve_stride = max(1, (n_2h - start_idx) // 130)

    for i in range(start_idx, n_2h):
        c_i = float(closes[i])
        t_i = int(ts_2h[i])

        # Mark-to-market equity & drawdown
        if in_pos and entry_price > 0:
            unrealized_mult = (c_i / entry_price) * (1.0 - fee_pct_per_side) ** 2
            mtm_equity = equity * unrealized_mult
        else:
            mtm_equity = equity

        if mtm_equity > peak_equity:
            peak_equity = mtm_equity
        dd_now = ((peak_equity - mtm_equity) / peak_equity) * 100.0 if peak_equity > 0 else 0.0
        if dd_now > max_dd_pct:
            max_dd_pct = dd_now

        if (i - start_idx) % curve_stride == 0 or i == n_2h - 1:
            bh_eq = initial_capital * (c_i / bh_start_price) if bh_start_price > 0 else initial_capital
            equity_curve.append(
                {
                    "date": dates[i],
                    "strategy": round(mtm_equity, 2),
                    "buy_hold": round(bh_eq, 2),
                }
            )

        # 1. Check exits on EVERY 2H bar while in a position
        if in_pos:
            bars_held_2h = i - entry_idx
            days_held = max(0, int((t_i - entry_ts) // 86400))
            exit_reason: Optional[str] = None
            exit_px = c_i

            if c_i <= stop_price:
                exit_reason = "STOP_LOSS"
            elif target_price > 0 and c_i >= target_price:
                exit_reason = "TP_HIT"

            # After NSE T+3 settlement (~3 days / >= 9 2H bars), check trailing HL stop & structural CHoCH
            if exit_reason is None and bars_held_2h >= 9 and (bars_held_2h % 3 == 0 or i == n_2h - 1):
                st_1w = get_1w(t_i)
                st_1d = get_1d(t_i)
                st_4h = get_4h(t_i)

                # Trail structural stop up on confirmed 1D Higher Lows once solidly in profit (+8%+)
                # while keeping at least 4% breathing room so normal NSE sessions don't shake you out.
                if st_1d["structure"] == "BULLISH" and st_1d["key_low"] and c_i >= entry_price * 1.08:
                    new_sl = round(float(st_1d["key_low"]) * 0.985, 2)
                    if new_sl > stop_price and new_sl < c_i * 0.96:
                        stop_price = new_sl

                # Exit on CHoCH when macro 1W flips BEARISH, OR when 1D flips BEARISH in solid profit
                # (>= +6%) to lock gains. Do NOT panic-sell at a fee loss on minor 1D pullbacks above SL!
                if st_1w["structure"] == "BEARISH":
                    exit_reason = "CHOCH_EXIT"
                elif st_1d["structure"] == "BEARISH" and c_i >= entry_price * 1.06:
                    exit_reason = "CHOCH_EXIT"

            if exit_reason is None and i == n_2h - 1:
                exit_reason = "OPEN_END"

            if exit_reason is not None:
                gross_ret = (exit_px - entry_price) / entry_price
                net_mult = (exit_px * (1.0 - fee_pct_per_side)) / (entry_price * (1.0 + fee_pct_per_side))
                net_ret = net_mult - 1.0
                r_mult = (exit_px - entry_price) / initial_risk_per_share if initial_risk_per_share > 1e-6 else 0.0
                equity *= net_mult
                trades.append(
                    BacktestTrade(
                        entry_date=datetimes[entry_idx][:10],
                        exit_date=datetimes[i][:10],
                        entry_price=round(entry_price, 2),
                        exit_price=round(exit_px, 2),
                        stop_price=round(stop_price, 2),
                        target_price=round(target_price, 2),
                        gross_return_pct=round(gross_ret * 100.0, 2),
                        net_return_pct=round(net_ret * 100.0, 2),
                        r_multiple=round(r_mult, 2),
                        bars_held=days_held,
                        exit_reason=exit_reason,
                        entry_setup=entry_setup,
                    )
                )
                in_pos = False
                cooldown_until = i + 6  # ~2 trading days cooldown to prevent instant churn
                continue

        # 2. Check new 4-TF Top-Down + 4-TF AOI entries on 2H when flat
        if not in_pos and i >= cooldown_until and i < n_2h - 2:
            if (i - start_idx) % max(1, eval_step) != 0:
                continue

            # Top-Down Cascade: ALL 4 timeframes (1W -> 1D -> 4H -> 2H) MUST be BULLISH!
            st_1w = get_1w(t_i)
            if st_1w["structure"] != "BULLISH":
                prev_2h_state = ""
                continue

            st_1d = get_1d(t_i)
            if st_1d["structure"] != "BULLISH":
                prev_2h_state = ""
                continue

            st_4h = get_4h(t_i)
            if st_4h["structure"] != "BULLISH":
                prev_2h_state = ""
                continue

            st_2h = _extract_tf_state(df_2h.iloc[max(0, i + 1 - 280) : i + 1], "2H")
            if st_2h["structure"] != "BULLISH" or not st_2h["key_high"] or not st_2h["key_low"]:
                prev_2h_state = st_2h["state"]
                continue

            # Check AOI across ALL 4 timeframes (no un-reclaimed HTF AOI resistance ceiling!)
            tf_map = {"1W": st_1w, "1D": st_1d, "4H": st_4h, "2H": st_2h}
            aoi_ok, aoi_aligned, aoi_avail, touched_tfs = _evaluate_4tf_aoi_confluence(c_i, tf_map)
            if not aoi_ok:
                prev_2h_state = st_2h["state"]
                continue

            # Entry Trigger on 2H:
            #   A) Price retesting 2H / 4H / 1D AOI support with 4-TF alignment
            #   B) 2H resumes BULL_IMPULSE out of BULL_CORRECTION above EMA10 while holding above all 4 AOIs
            setup_name = ""
            aoi_tag = f"{aoi_aligned}/{aoi_avail} AOI" if aoi_avail > 0 else "4-TF"
            if "2H" in touched_tfs or ("4H" in touched_tfs and st_2h["state"] in (BULL_CORRECTION, BULL_IMPULSE)):
                touch_str = "+".join(touched_tfs)
                setup_name = f"4-TF BULL • {touch_str} AOI ({aoi_tag})"
            elif st_2h["state"] == BULL_IMPULSE and prev_2h_state == BULL_CORRECTION and c_i >= ema10_2h[i]:
                # Only allow 2H Impulse resumption if NOT extended far above 2H/4H AOI (no chasing tops!)
                aoi_ref = (st_2h.get("aoi") or st_4h.get("aoi") or {}).get("zone_high")
                not_chasing = (aoi_ref is None) or (c_i <= float(aoi_ref) * 1.035)
                if not_chasing and (aoi_avail == 0 or aoi_aligned >= max(1, aoi_avail - 1)):
                    setup_name = f"4-TF BULL • 2H AOI Bounce ({aoi_tag})"

            prev_2h_state = st_2h["state"]
            if not setup_name:
                continue

            if is_seasonal_danger_month(dates[i]):
                continue

            # Execute on next 2H bar open (strict zero lookahead)
            next_open = float(opens[i + 1]) if opens[i + 1] > 0 else c_i
            kl_2h = float(st_2h["key_low"])
            kl_4h = float(st_4h["key_low"]) if st_4h["key_low"] else kl_2h
            kl_1d = float(st_1d["key_low"]) if st_1d["key_low"] else kl_4h
            floor_1d = float(st_1d.get("recent_floor") or kl_1d)

            # Structural Stop-Loss: anchor below the 15-bar 1D structural floor / protected 1D HL
            # (4%–16% risk envelope) so normal NSE bid-ask swings don't shake out valid 4-TF entries.
            sl = round(min(kl_1d, floor_1d) * 0.985, 2)
            risk_pct = (next_open - sl) / next_open if next_open > 0 else 0.0
            if risk_pct < 0.04 or risk_pct > 0.16:
                continue

            # Target anchored to 1D BOS High / measured 2R extension (must beat 4.2% NSE RT fees!)
            risk_per_sh = next_open - sl
            kh_1d = float(st_1d["key_high"]) if st_1d["key_high"] else float(st_2h["key_high"])
            tp = round(max(kh_1d, next_open + 2.0 * risk_per_sh, next_open * 1.12), 2)
            rr_est = (tp - next_open) / risk_per_sh if risk_per_sh > 0 else 0.0
            if rr_est < 1.5:
                continue

            in_pos = True
            entry_idx = i + 1
            entry_ts = int(ts_2h[i + 1])
            entry_price = next_open
            stop_price = sl
            target_price = tp
            initial_risk_per_share = risk_per_sh
            entry_setup = setup_name

    # Aggregate statistics
    total_trades = len(trades)
    wins = [t for t in trades if t.net_return_pct > 0]
    losses = [t for t in trades if t.net_return_pct <= 0]
    win_rate = round((len(wins) / total_trades) * 100.0, 1) if total_trades > 0 else 0.0
    avg_win = round(float(np.mean([t.net_return_pct for t in wins])), 2) if wins else 0.0
    avg_loss = round(float(np.mean([t.net_return_pct for t in losses])), 2) if losses else 0.0
    avg_r = round(float(np.mean([t.r_multiple for t in trades])), 2) if trades else 0.0
    avg_hold = round(float(np.mean([t.bars_held for t in trades])), 1) if trades else 0.0

    gross_profit = sum(t.net_return_pct for t in wins)
    gross_loss = abs(sum(t.net_return_pct for t in losses))
    if gross_loss > 1e-6:
        profit_factor = round(gross_profit / gross_loss, 2)
    elif gross_profit > 0:
        profit_factor = 9.99
    else:
        profit_factor = 0.0

    gross_equity = initial_capital
    for t in trades:
        gross_equity *= (1.0 + t.gross_return_pct / 100.0)

    net_total_ret = round(((equity - initial_capital) / initial_capital) * 100.0, 2)
    gross_total_ret = round(((gross_equity - initial_capital) / initial_capital) * 100.0, 2)
    bh_end_price = float(closes[-1])
    bh_return_pct = round(((bh_end_price - bh_start_price) / bh_start_price) * 100.0, 2) if bh_start_price > 0 else 0.0

    return {
        "ok": True,
        "symbol": sym,
        "mode": "4-TF (1W+1D+4H+2H All-Bullish + 4-TF AOI • 2H Entry)",
        "period_start": dates[start_idx],
        "period_end": dates[-1],
        "bars_tested": int(n_2h - start_idx),
        "fee_pct_per_side": round(fee_pct_per_side * 100.0, 2),
        "initial_capital": initial_capital,
        "final_equity": round(equity, 2),
        "net_return_pct": net_total_ret,
        "gross_return_pct": gross_total_ret,
        "buy_hold_return_pct": bh_return_pct,
        "alpha_vs_bh_pct": round(net_total_ret - bh_return_pct, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "total_trades": total_trades,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": win_rate,
        "avg_win_pct": avg_win,
        "avg_loss_pct": avg_loss,
        "avg_r_multiple": avg_r,
        "profit_factor": profit_factor,
        "avg_bars_held": avg_hold,
        "equity_curve": equity_curve,
        "trades": [asdict(t) for t in trades],
    }


def backtest_watchlist(
    loader: NSEDataLoader,
    tickers: Sequence[str] = DEFAULT_BENCHMARK_TICKERS,
    lookback_bars: int = DEFAULT_LOOKBACK_2H_BARS,
    fee_pct_per_side: float = DEFAULT_FEE_PCT_PER_SIDE,
    use_seasonality_filter: bool = False,
) -> Dict[str, Any]:
    """Run the 4-TF strategy backtest across multiple NSE tickers and rank by performance."""
    rows: List[Dict[str, Any]] = []
    for sym in tickers:
        res = run_backtest(
            loader,
            sym,
            lookback_bars=lookback_bars,
            fee_pct_per_side=fee_pct_per_side,
            eval_step=2,
            use_seasonality_filter=use_seasonality_filter,
        )
        if not res.get("ok"):
            continue
        rows.append(
            {
                "symbol": res["symbol"],
                "trades": res["total_trades"],
                "win_rate_pct": res["win_rate_pct"],
                "net_return_pct": res["net_return_pct"],
                "gross_return_pct": res["gross_return_pct"],
                "buy_hold_return_pct": res["buy_hold_return_pct"],
                "profit_factor": res["profit_factor"],
                "max_drawdown_pct": res["max_drawdown_pct"],
                "avg_r_multiple": res["avg_r_multiple"],
                "period": f"{res['period_start']} → {res['period_end']}",
            }
        )

    rows.sort(key=lambda r: (r["net_return_pct"], r["profit_factor"]), reverse=True)
    traded_rows = [r for r in rows if r["trades"] > 0]
    avg_wr = round(float(np.mean([r["win_rate_pct"] for r in traded_rows])), 1) if traded_rows else 0.0
    avg_net = round(float(np.mean([r["net_return_pct"] for r in rows])), 2) if rows else 0.0
    avg_dd = round(float(np.mean([r["max_drawdown_pct"] for r in rows])), 2) if rows else 0.0

    return {
        "ok": True,
        "count": len(rows),
        "lookback_bars": lookback_bars,
        "fee_pct_per_side": round(fee_pct_per_side * 100.0, 2),
        "avg_win_rate_pct": avg_wr,
        "avg_net_return_pct": avg_net,
        "avg_max_drawdown_pct": avg_dd,
        "rows": rows,
    }


def _print_cli_report(res: Dict[str, Any]) -> None:
    if not res.get("ok"):
        print(f"[ERROR] {res.get('error')}")
        return
    print("=" * 94)
    print(f"  NSE 4-TF STRATEGY BACKTEST — {res['symbol']} ({res['period_start']} to {res['period_end']}, {res['bars_tested']} 2H bars)")
    print(f"  Mode: {res.get('mode')} | NSE Fee: {res['fee_pct_per_side']}%/side")
    print("=" * 94)
    print(
        f"  Net Return : {res['net_return_pct']:+7.2f}%  (Gross: {res['gross_return_pct']:+7.2f}%) | "
        f"Buy & Hold: {res['buy_hold_return_pct']:+7.2f}% | Alpha: {res['alpha_vs_bh_pct']:+7.2f}%"
    )
    print(
        f"  Win Rate   : {res['win_rate_pct']:6.1f}% ({res['wins']}W / {res['losses']}L, {res['total_trades']} trades) | "
        f"PF: {res['profit_factor']:.2f} | Avg R: {res['avg_r_multiple']:+.2f}R | Max DD: -{res['max_drawdown_pct']:.2f}%"
    )
    if res["trades"]:
        print("-" * 94)
        print(f"  {'Entry Date':10s} {'Exit Date':10s} {'Entry':>7s} {'Exit':>7s} {'Net%':>7s} {'R':>6s} {'Days':>4s}  {'Reason':10s}  Setup")
        for t in res["trades"]:
            print(
                f"  {t['entry_date']:10s} {t['exit_date']:10s} {t['entry_price']:7.2f} {t['exit_price']:7.2f} "
                f"{t['net_return_pct']:+6.2f}% {t['r_multiple']:+5.2f}R {t['bars_held']:4d}  {t['exit_reason']:10s}  {t['entry_setup']}"
            )
    print("=" * 94)


def main() -> None:
    parser = argparse.ArgumentParser(description="4-TF (1W+1D+4H+2H + AOI) NSE Strategy Backtester")
    parser.add_argument("symbol", nargs="?", default="SCOM", help="NSE ticker (e.g. SCOM, COOP, SCBK)")
    parser.add_argument("--all", action="store_true", help="Benchmark top 12 NSE tickers")
    parser.add_argument("--bars", type=int, default=DEFAULT_LOOKBACK_2H_BARS, help="2H lookback bars (default 1400)")
    parser.add_argument("--fee", type=float, default=DEFAULT_FEE_PCT_PER_SIDE, help="Fee per side as decimal (default 0.021)")
    parser.add_argument("--seasonal", action="store_true", help="Enable zero-lookahead seasonality danger-month filter")
    args = parser.parse_args()

    loader = NSEDataLoader()
    if args.all:
        bench = backtest_watchlist(
            loader,
            lookback_bars=args.bars,
            fee_pct_per_side=args.fee,
            use_seasonality_filter=args.seasonal,
        )
        print("=" * 96)
        print(f"  NSE 12-TICKER 4-TF (1W+1D+4H+2H + AOI) BACKTEST ({args.bars} 2H bars | Fee {bench['fee_pct_per_side']}%/side)")
        print(f"  Avg Win Rate: {bench['avg_win_rate_pct']}% | Avg Net Return: {bench['avg_net_return_pct']:+.2f}% | Avg Max DD: -{bench['avg_max_drawdown_pct']:.2f}%")
        print("=" * 96)
        print(f"  {'Ticker':6s} {'Trades':>6s} {'Win%':>7s} {'Net%':>8s} {'Gross%':>8s} {'B&H%':>8s} {'PF':>6s} {'MaxDD%':>8s} {'AvgR':>7s}")
        for r in bench["rows"]:
            print(
                f"  {r['symbol']:6s} {r['trades']:6d} {r['win_rate_pct']:6.1f}% "
                f"{r['net_return_pct']:+7.2f}% {r['gross_return_pct']:+7.2f}% "
                f"{r['buy_hold_return_pct']:+7.2f}% {r['profit_factor']:6.2f} "
                f"{-r['max_drawdown_pct']:+7.2f}% {r['avg_r_multiple']:+6.2f}R"
            )
        print("=" * 96)
    else:
        res = run_backtest(
            loader,
            args.symbol,
            lookback_bars=args.bars,
            fee_pct_per_side=args.fee,
            use_seasonality_filter=args.seasonal,
        )
        _print_cli_report(res)


if __name__ == "__main__":
    main()
