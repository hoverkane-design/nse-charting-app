"""
Top-Down Nested-Fractal Market Structure Strategy Engine.

Integrates the user's `trading.py` StructureInterpreter (Weekly -> Daily -> 4H -> 2H -> 1H)
with automatic swing pivot detection (HH/HL/LH/LL), pullback classification,
and automatic chart drawing generation (structure legs, BOS/Invalidation levels,
and pullback break trendlines).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from data_loader import NSEDataLoader

TIMEFRAME_ORDER = ["Weekly", "Daily", "4H", "2H", "1H"]
TF_LABEL_TO_CODE: Dict[str, str] = {
    "Weekly": "1W",
    "Daily": "1D",
    "4H": "4H",
    "2H": "2H",
    "1H": "1H",
}
TF_CODE_TO_LABEL: Dict[str, str] = {v: k for k, v in TF_LABEL_TO_CODE.items()}

# The five states a timeframe can be in (matching trading.py)
BULL_IMPULSE = "BULL_IMPULSE"
BULL_CORRECTION = "BULL_CORRECTION"
BEAR_IMPULSE = "BEAR_IMPULSE"
BEAR_CORRECTION = "BEAR_CORRECTION"
RANGE = "RANGE"

STATE_LABELS: Dict[str, str] = {
    BULL_IMPULSE: "Bullish (impulse)",
    BULL_CORRECTION: "Bullish (correcting)",
    BEAR_IMPULSE: "Bearish (impulse)",
    BEAR_CORRECTION: "Bearish (correcting)",
    RANGE: "Ranging",
}


def classify(structure: str, pullback: bool) -> str:
    if structure == "BULLISH":
        return BULL_CORRECTION if pullback else BULL_IMPULSE
    if structure == "BEARISH":
        return BEAR_CORRECTION if pullback else BEAR_IMPULSE
    return RANGE


@dataclass
class SwingPivot:
    index: int
    timestamp: int
    price: float
    kind: str       # "HIGH" or "LOW"
    label: str = ""  # "HH", "LH", "HL", "LL", "H", "L"


@dataclass
class TimeframeStructure:
    tf_label: str
    tf_code: str
    structure: str          # "BULLISH", "BEARISH", "RANGING"
    pullback: bool
    state: str              # BULL_IMPULSE, etc.
    pivots: List[SwingPivot] = field(default_factory=list)
    last_close: float = 0.0
    key_high: Optional[SwingPivot] = None
    key_low: Optional[SwingPivot] = None
    bar_count: int = 0
    aoi: Optional[Dict[str, Any]] = None  # S&R Polarity Flip Area of Interest between key_low & key_high
    internal_pivots: List[SwingPivot] = field(default_factory=list)
    internal_structure: str = "RANGING"   # "BULLISH", "BEARISH", "RANGING" for active internal sub-structure
    live_pivot: Optional[SwingPivot] = None


# ----------------------------------------------------------------------
# Close-Line Volatility-Adaptive Swing Pivot & Market Structure Detector
# ----------------------------------------------------------------------
# Calibrated per timeframe on CLOSE prices (Line Graph):
#   (close_vol_multiplier, min_pct_move, min_bars_between_pivots)
# Detecting swings directly on the close-price line eliminates NSE's noisy
# single-trade outlier wicks (e.g. 100-share spikes) so HH/HL/LH/LL and
# internal structures match the clean Close Line Graph across 1W->1D->4H->2H->1H.
TF_ZIGZAG_PARAMS: Dict[str, Tuple[float, float, int]] = {
    "1W": (2.00, 0.050, 2),
    "1D": (1.45, 0.015, 2),
    "4H": (1.55, 0.011, 2),
    "2H": (1.60, 0.009, 2),
    "1H": (1.65, 0.008, 2),
}

# Tighter internal close-line sub-structure parameters used to track developing
# internal HH/HL/LH/LL legs inside the active external range and on the live tail.
TF_INTERNAL_PARAMS: Dict[str, Tuple[float, float, int]] = {
    "1W": (1.20, 0.025, 1),
    "1D": (0.95, 0.010, 1),
    "4H": (0.95, 0.007, 1),
    "2H": (0.95, 0.006, 1),
    "1H": (0.95, 0.005, 1),
}

# Exact Close-Line Turn noise floor per timeframe (ALL 5 TFs: 1W / 1D / 4H / 2H / 1H).
# Instead of a coarse ZigZag that draws one straight line over the line graph
# and jumps internal structures, we extract EVERY exact geometric peak & valley
# of the Close Line Chart and ONLY prune strictly nested sub-noise micro-jitters
# smaller than these floors (never skipping 1-bar V-turns or internal LL/HH breaks!).
LINE_TURN_NOISE_PCT: Dict[str, float] = {
    "1W": 0.020,   # 2.0% on Weekly close-line (catches real multi-week LH->LL reversals like SLAM/ABSA/BOC)
    "1D": 0.015,   # 1.5% on Daily close-line (exact line turns, no 1D whipsaw)
    "4H": 0.010,   # 1.0% on 4H close-line
    "2H": 0.008,   # 0.8% on 2H close-line
    "1H": 0.006,   # 0.6% on 1H close-line
}

LINE_INTERNAL_NOISE_PCT: Dict[str, float] = {
    "1W": 0.010,
    "1D": 0.007,
    "4H": 0.0045,
    "2H": 0.0035,
    "1H": 0.0025,
}

# Deeper lookback per timeframe so we always capture the true macro HH/HL or LH/LL origin
# before walking forward with strict BOS (continuation) & CHoCH (reversal) rules.
TF_LOOKBACK_BARS: Dict[str, int] = {
    "1W": 520,
    "1D": 600,
    "4H": 600,
    "2H": 600,
    "1H": 600,
}


def _detect_line_chart_turns(
    df: pd.DataFrame,
    tf_code: str = "4H",
    lookback: int = 600,
    min_pct_override: Optional[float] = None,
) -> Tuple[List[SwingPivot], int, int, float]:
    """
    Replicate the exact turning points (peaks & valleys) of the Close-Price Line Chart.

    1. Collapses consecutive flat closes to their exact corner vertex (last bar of a flat run).
    2. Extracts EVERY geometric peak (close > prev & close > next) and valley (close < prev & close < next)
       with NO `min_bars` delay, so sharp 1-bar V-turns and internal breaks are never skipped.
    3. Applies topological persistence pruning ONLY to strictly nested micro-wiggles smaller than
       `LINE_TURN_NOISE_PCT[tf_code]`, guaranteeing outer highs/lows and internal structures stay intact.
    """
    if df is None or len(df) < 5:
        return [], 0, 0, 0.0

    start_offset = max(0, len(df) - lookback)
    sub = df.iloc[start_offset:].reset_index(drop=True)
    closes = sub["close"].to_numpy(dtype=float)
    times = (pd.to_datetime(sub["time"]).astype("datetime64[ns]").astype("int64") // 10**9).to_numpy()
    n = len(closes)

    # 1. Collapse flat zero-change runs to exact bend vertices
    pts: List[Tuple[int, float]] = []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(closes[j + 1] - closes[i]) <= 1e-9:
            j += 1
        pts.append((j, float(closes[i])))
        i = j + 1

    if len(pts) < 3:
        return [], 0, start_offset + n - 1, float(closes[-1])

    # 2. Extract every exact peak and valley of the Close Line
    turns: List[List[Any]] = []
    for k in range(1, len(pts) - 1):
        p_prev = pts[k - 1][1]
        idx_c, p_cur = pts[k]
        p_next = pts[k + 1][1]
        if p_cur > p_prev and p_cur > p_next:
            turns.append([idx_c, p_cur, "HIGH"])
        elif p_cur < p_prev and p_cur < p_next:
            turns.append([idx_c, p_cur, "LOW"])

    if not turns:
        return [], 0, start_offset + n - 1, float(closes[-1])

    # 3. Topological persistence pruning of strictly nested sub-noise micro-wiggles only
    min_pct = (
        min_pct_override
        if min_pct_override is not None
        else LINE_TURN_NOISE_PCT.get(tf_code, 0.004)
    )
    while len(turns) >= 4:
        best_k = -1
        best_amp = min_pct
        for k in range(1, len(turns) - 2):
            p_prev = turns[k - 1][1]
            p_a = turns[k][1]
            p_b = turns[k + 1][1]
            p_next = turns[k + 2][1]
            amp = abs(p_b - p_a) / max(min(p_a, p_b), 1e-6)
            if amp >= best_amp:
                continue
            if turns[k][2] == "HIGH":
                nested = (p_prev <= p_b) and (p_next >= p_a)
            else:
                nested = (p_prev >= p_b) and (p_next <= p_a)
            if nested:
                best_amp = amp
                best_k = k
        if best_k < 0:
            break
        del turns[best_k : best_k + 2]

    # 4. Label HH / LH / EH / HL / LL / EL on the exact line-chart turns (0.3% equal tolerance)
    pivots: List[SwingPivot] = []
    last_high: Optional[float] = None
    last_low: Optional[float] = None
    for loc_idx, px, kind in turns:
        if kind == "HIGH":
            if last_high is None:
                lbl = "H"
            elif px > last_high * 1.003:
                lbl = "HH"
            elif px < last_high * 0.997:
                lbl = "LH"
            else:
                lbl = "EH"
            last_high = px
        else:
            if last_low is None:
                lbl = "L"
            elif px > last_low * 1.003:
                lbl = "HL"
            elif px < last_low * 0.997:
                lbl = "LL"
            else:
                lbl = "EL"
            last_low = px
        pivots.append(
            SwingPivot(
                index=start_offset + loc_idx,
                timestamp=int(times[loc_idx]),
                price=px,
                kind=kind,
                label=lbl,
            )
        )

    last_t = turns[-1]
    live_dir = -1 if last_t[2] == "HIGH" else 1
    tail_slice = closes[last_t[0] :]
    rel_j = int(np.argmax(tail_slice)) if live_dir == 1 else int(np.argmin(tail_slice))
    live_idx = start_offset + last_t[0] + rel_j
    live_px = float(closes[last_t[0] + rel_j])
    return pivots, live_dir, live_idx, live_px


def _detect_zigzag_state(
    df: pd.DataFrame,
    tf_code: str = "1D",
    lookback: int = 260,
    sensitivity: float = 1.0,
    params_map: Optional[Dict[str, Tuple[float, float, int]]] = None,
) -> Tuple[List[SwingPivot], int, int, float]:
    """
    Close-line (Line Graph) volatility-adaptive ZigZag swing detector.

    Operates directly on `close` prices and close-to-close volatility so lone
    illiquid NSE wicks never fabricate false highs/lows or invert HH/HL/LH/LL.

    Returns `(pivots, live_dir, live_ext_index, live_ext_price)`:
      - `pivots`: strictly alternating confirmed close swings labeled HH/LH/EH/HL/LL/EL
      - `live_dir`: +1 if currently seeking next swing high, -1 if seeking next swing low, 0 undecided
      - `live_ext_index`, `live_ext_price`: the unconfirmed leading close extremum on the live leg
    """
    if df is None or len(df) < 12:
        return [], 0, 0, 0.0

    start_offset = max(0, len(df) - lookback)
    sub = df.iloc[start_offset:].reset_index(drop=True)
    n = len(sub)

    closes = sub["close"].to_numpy(dtype=float)
    times = (pd.to_datetime(sub["time"]).astype("datetime64[ns]").astype("int64") // 10**9).to_numpy()

    # Pure close-to-close volatility (Wilder EMA-14 of |close[i] - close[i-1]|)
    dc = np.abs(np.diff(closes, prepend=closes[0]))
    c_vol = pd.Series(dc).ewm(alpha=1.0 / 14.0, adjust=False).mean().to_numpy(dtype=float)

    pmap = params_map or TF_ZIGZAG_PARAMS
    base_vol_mult, base_min_pct, base_min_bars = pmap.get(tf_code, (1.25, 0.010, 1))
    vol_mult = base_vol_mult * sensitivity
    min_pct = base_min_pct * sensitivity
    min_bars = max(1, int(round(base_min_bars * sensitivity)))

    def _thresh(idx: int, ref_price: float) -> float:
        return max(vol_mult * float(c_vol[idx]), min_pct * max(float(ref_price), 1e-6))

    pivots: List[SwingPivot] = []
    direction = 0
    ext_idx = 0
    ext_high, ext_high_idx = float(closes[0]), 0
    ext_low, ext_low_idx = float(closes[0]), 0

    for i in range(1, n):
        c_i = float(closes[i])

        if direction == 0:
            if c_i > ext_high:
                ext_high, ext_high_idx = c_i, i
            if c_i < ext_low:
                ext_low, ext_low_idx = c_i, i

            if (c_i - ext_low) >= _thresh(i, ext_low) and (i - ext_low_idx) >= min_bars:
                pivots.append(
                    SwingPivot(
                        index=start_offset + ext_low_idx,
                        timestamp=int(times[ext_low_idx]),
                        price=ext_low,
                        kind="LOW",
                    )
                )
                direction = 1
                j = ext_low_idx + 1 + int(np.argmax(closes[ext_low_idx + 1 : i + 1]))
                ext_idx = j
                ext_high = float(closes[j])
            elif (ext_high - c_i) >= _thresh(i, ext_high) and (i - ext_high_idx) >= min_bars:
                pivots.append(
                    SwingPivot(
                        index=start_offset + ext_high_idx,
                        timestamp=int(times[ext_high_idx]),
                        price=ext_high,
                        kind="HIGH",
                    )
                )
                direction = -1
                j = ext_high_idx + 1 + int(np.argmin(closes[ext_high_idx + 1 : i + 1]))
                ext_idx = j
                ext_low = float(closes[j])
        elif direction == 1:
            if c_i >= ext_high:
                ext_high = c_i
                ext_idx = i
            if (ext_high - c_i) >= _thresh(i, ext_high) and (i - ext_idx) >= min_bars:
                pivots.append(
                    SwingPivot(
                        index=start_offset + ext_idx,
                        timestamp=int(times[ext_idx]),
                        price=ext_high,
                        kind="HIGH",
                    )
                )
                direction = -1
                j = ext_idx + 1 + int(np.argmin(closes[ext_idx + 1 : i + 1]))
                ext_idx = j
                ext_low = float(closes[j])
        else:
            if c_i <= ext_low:
                ext_low = c_i
                ext_idx = i
            if (c_i - ext_low) >= _thresh(i, ext_low) and (i - ext_idx) >= min_bars:
                pivots.append(
                    SwingPivot(
                        index=start_offset + ext_idx,
                        timestamp=int(times[ext_idx]),
                        price=ext_low,
                        kind="LOW",
                    )
                )
                direction = 1
                j = ext_idx + 1 + int(np.argmax(closes[ext_idx + 1 : i + 1]))
                ext_idx = j
                ext_high = float(closes[j])

    # Label HH / LH / EH / HL / LL / EL with 0.3% equal-level tolerance
    last_high: Optional[float] = None
    last_low: Optional[float] = None
    for p in pivots:
        if p.kind == "HIGH":
            if last_high is None:
                p.label = "H"
            elif p.price > last_high * 1.003:
                p.label = "HH"
            elif p.price < last_high * 0.997:
                p.label = "LH"
            else:
                p.label = "EH"
            last_high = p.price
        else:
            if last_low is None:
                p.label = "L"
            elif p.price > last_low * 1.003:
                p.label = "HL"
            elif p.price < last_low * 0.997:
                p.label = "LL"
            else:
                p.label = "EL"
            last_low = p.price

    live_ext_price = ext_high if direction == 1 else ext_low
    return pivots, direction, start_offset + ext_idx, float(live_ext_price)


def detect_swings(
    df: pd.DataFrame,
    left: int = 4,
    right: int = 4,
    lookback: int = 240,
    tf_code: str = "1D",
    sensitivity: Optional[float] = None,
) -> List[SwingPivot]:
    """
    Detect alternating swing highs and swing lows using the ATR-adaptive
    ZigZag detector and label each swing as HH, LH, EH, HL, LL, or EL.

    Preserves the legacy `(left, right)` parameters for callers requesting tighter
    internal pullback sub-swings (e.g., `left=2, right=2` maps to `TF_INTERNAL_PARAMS`).
    """
    use_internal = (sensitivity is None and min(left, right) <= 2)
    eff_sens = 1.0 if sensitivity is None else sensitivity
    pivots, _, _, _ = _detect_zigzag_state(
        df,
        tf_code=tf_code,
        lookback=lookback,
        sensitivity=eff_sens,
        params_map=TF_INTERNAL_PARAMS if use_internal else TF_ZIGZAG_PARAMS,
    )
    return pivots


def _step_structure_pivot(
    p: SwingPivot,
    structure: str,
    key_high: Optional[SwingPivot],
    key_low: Optional[SwingPivot],
    prev_h: Optional[SwingPivot],
    last_h: Optional[SwingPivot],
    prev_l: Optional[SwingPivot],
    last_l: Optional[SwingPivot],
    pb_low: Optional[SwingPivot],
    pb_lh: Optional[SwingPivot],
    pb_high: Optional[SwingPivot],
    pb_hl: Optional[SwingPivot],
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    times: np.ndarray,
    eps: float = 0.003,
) -> Tuple[
    str,
    Optional[SwingPivot],
    Optional[SwingPivot],
    Optional[SwingPivot],
    Optional[SwingPivot],
    Optional[SwingPivot],
    Optional[SwingPivot],
    Optional[SwingPivot],
    Optional[SwingPivot],
    Optional[SwingPivot],
    Optional[SwingPivot],
]:
    """Advance the forward-walking BOS / CHoCH / internal-shift state machine by one pivot."""
    if p.kind == "HIGH":
        prev_h, last_h = last_h, p
    else:
        prev_l, last_l = last_l, p

    hi_mul = 1.0 + eps
    lo_mul = 1.0 - eps

    if structure == "RANGING":
        if prev_h and last_h and prev_l and last_l:
            if last_h.price > prev_h.price * hi_mul and last_l.price > prev_l.price * hi_mul:
                structure = "BULLISH"
                key_high = SwingPivot(last_h.index, last_h.timestamp, last_h.price, "HIGH", "HH")
                key_low = SwingPivot(last_l.index, last_l.timestamp, last_l.price, "LOW", "HL")
                pb_low = pb_lh = None
            elif last_h.price < prev_h.price * lo_mul and last_l.price < prev_l.price * lo_mul:
                structure = "BEARISH"
                key_high = SwingPivot(last_h.index, last_h.timestamp, last_h.price, "HIGH", "LH")
                key_low = SwingPivot(last_l.index, last_l.timestamp, last_l.price, "LOW", "LL")
                pb_high = pb_hl = None

    elif structure == "BULLISH" and key_high is not None and key_low is not None:
        if p.kind == "HIGH":
            if p.price > key_high.price * hi_mul:
                # Bullish BOS (new HH): anchor protected HL to the actual launch swing low
                # if an ascending multi-swing base formed after key_high; else deepest dip since old HH
                if (
                    last_l is not None
                    and last_l.index > key_high.index
                    and prev_h is not None
                    and prev_h.index > key_high.index
                    and last_l.index > prev_h.index
                    and pb_low is not None
                    and last_l.price > pb_low.price * hi_mul
                ):
                    key_low = SwingPivot(last_l.index, last_l.timestamp, last_l.price, "LOW", "HL")
                elif p.index > key_high.index:
                    seg_start = min(key_high.index + 1, p.index)
                    seg_lows = lows[seg_start : p.index + 1]
                    hl_idx = seg_start + int(np.argmin(seg_lows))
                    key_low = SwingPivot(hl_idx, int(times[hl_idx]), float(lows[hl_idx]), "LOW", "HL")
                key_high = SwingPivot(p.index, p.timestamp, p.price, "HIGH", "HH")
                pb_low = pb_lh = None
            elif pb_low is not None:
                # Failed breakout (Lower High OR Equal High double-top) arms internal reversal trigger
                pb_lh = p
        else:
            seg_c = closes[key_low.index + 1 : min(len(closes), p.index + 2)]
            broke_key_low = (
                p.price < key_low.price * lo_mul
                and len(seg_c) > 0
                and float(np.min(seg_c)) < key_low.price * lo_mul
            )
            seg_pb_c = (
                closes[pb_low.index + 1 : min(len(closes), p.index + 2)]
                if pb_low is not None
                else np.array([], dtype=float)
            )
            confirmed_lh_ll = (
                pb_low is not None
                and pb_lh is not None
                and p.price < pb_low.price * lo_mul
                and len(seg_pb_c) > 0
                and float(np.min(seg_pb_c)) < pb_low.price * lo_mul
            )
            if broke_key_low:
                structure = "BEARISH"
                # Anchor protected LH directly to the recent Lower High that launched the breakdown
                if pb_lh is not None and pb_lh.index >= key_high.index:
                    key_high = SwingPivot(pb_lh.index, pb_lh.timestamp, pb_lh.price, "HIGH", "LH")
                elif last_h is not None and last_h.index > key_low.index:
                    key_high = SwingPivot(last_h.index, last_h.timestamp, last_h.price, "HIGH", "LH")
                else:
                    seg_h = highs[key_low.index : p.index + 1]
                    lh_idx = key_low.index + int(np.argmax(seg_h))
                    key_high = SwingPivot(lh_idx, int(times[lh_idx]), float(highs[lh_idx]), "HIGH", "LH")
                key_low = SwingPivot(p.index, p.timestamp, p.price, "LOW", "LL")
                pb_high = pb_hl = None
            elif confirmed_lh_ll and pb_lh is not None:
                structure = "BEARISH"
                key_high = SwingPivot(pb_lh.index, pb_lh.timestamp, pb_lh.price, "HIGH", "LH")
                key_low = SwingPivot(p.index, p.timestamp, p.price, "LOW", "LL")
                pb_high = pb_hl = None
            else:
                if pb_low is None or p.price < pb_low.price:
                    pb_low = p
                    pb_lh = None

    elif structure == "BEARISH" and key_high is not None and key_low is not None:
        if p.kind == "LOW":
            if p.price < key_low.price * lo_mul:
                # Bearish BOS (new LL): anchor protected LH to the actual launch swing high
                # if a descending multi-swing wedge/coil formed after key_low; else highest bounce since old LL
                if (
                    last_h is not None
                    and last_h.index > key_low.index
                    and prev_l is not None
                    and prev_l.index > key_low.index
                    and last_h.index > prev_l.index
                    and pb_high is not None
                    and last_h.price < pb_high.price * lo_mul
                ):
                    key_high = SwingPivot(last_h.index, last_h.timestamp, last_h.price, "HIGH", "LH")
                elif p.index > key_low.index:
                    seg_start = min(key_low.index + 1, p.index)
                    seg_highs = highs[seg_start : p.index + 1]
                    lh_idx = seg_start + int(np.argmax(seg_highs))
                    key_high = SwingPivot(lh_idx, int(times[lh_idx]), float(highs[lh_idx]), "HIGH", "LH")
                key_low = SwingPivot(p.index, p.timestamp, p.price, "LOW", "LL")
                pb_high = pb_hl = None
            elif pb_high is not None:
                # Held bottom (Higher Low OR Equal Low double-bottom) arms internal reversal trigger
                pb_hl = p
        else:
            seg_c = closes[key_high.index + 1 : min(len(closes), p.index + 2)]
            broke_key_high = (
                p.price > key_high.price * hi_mul
                and len(seg_c) > 0
                and float(np.max(seg_c)) > key_high.price * hi_mul
            )
            seg_pb_c = (
                closes[pb_high.index + 1 : min(len(closes), p.index + 2)]
                if pb_high is not None
                else np.array([], dtype=float)
            )
            confirmed_hl_hh = (
                pb_high is not None
                and pb_hl is not None
                and p.price > pb_high.price * hi_mul
                and len(seg_pb_c) > 0
                and float(np.max(seg_pb_c)) > pb_high.price * hi_mul
            )
            if broke_key_high:
                structure = "BULLISH"
                if pb_hl is not None and pb_hl.index >= key_low.index:
                    key_low = SwingPivot(pb_hl.index, pb_hl.timestamp, pb_hl.price, "LOW", "HL")
                elif last_l is not None and last_l.index > key_high.index:
                    key_low = SwingPivot(last_l.index, last_l.timestamp, last_l.price, "LOW", "HL")
                else:
                    seg_l = lows[key_high.index : p.index + 1]
                    hl_idx = key_high.index + int(np.argmin(seg_l))
                    key_low = SwingPivot(hl_idx, int(times[hl_idx]), float(lows[hl_idx]), "LOW", "HL")
                key_high = SwingPivot(p.index, p.timestamp, p.price, "HIGH", "HH")
                pb_low = pb_lh = None
            elif confirmed_hl_hh and pb_hl is not None:
                structure = "BULLISH"
                key_low = SwingPivot(pb_hl.index, pb_hl.timestamp, pb_hl.price, "LOW", "HL")
                key_high = SwingPivot(p.index, p.timestamp, p.price, "HIGH", "HH")
                pb_low = pb_lh = None
            else:
                if pb_high is None or p.price > pb_high.price:
                    pb_high = p
                    pb_hl = None

    return (
        structure,
        key_high,
        key_low,
        prev_h,
        last_h,
        prev_l,
        last_l,
        pb_low,
        pb_lh,
        pb_high,
        pb_hl,
    )


def _detect_ranging_box(
    pivots: List[SwingPivot],
    last_close: float,
    n_bars: int,
    structure: str,
    key_high: Optional[SwingPivot],
    key_low: Optional[SwingPivot],
    tf_code: str,
) -> Optional[Tuple[SwingPivot, SwingPivot]]:
    """
    Detect when a non-Weekly timeframe is trapped in a flat sideways consolidation box
    (overlapping horizontal highs & lows with negligible net drift and no active breakout),
    returning `(range_high_pivot, range_low_pivot)` or `None`.
    """
    # Tight flat-channel check for pinned sideways consolidation (e.g. FMLY 26.95-27.00,
    # CARB 33.80-34.00, KNRE 3.93-4.02) where coarse ZigZag produces too few swings.
    return _detect_ranging_box_core(
        pivots=pivots,
        last_close=last_close,
        n_bars=n_bars,
        structure=structure,
        key_high=key_high,
        key_low=key_low,
        tf_code=tf_code,
    )


def _detect_flat_channel_range(
    closes: np.ndarray,
    times: np.ndarray,
    tf_code: str,
) -> Optional[Tuple[SwingPivot, SwingPivot]]:
    """
    Detect pinned sideways boxes where price oscillates horizontally with negligible net drift:
      - Ultra-tight flat channels (<=2.4% range over 14-16 bars)
      - Tight horizontal multi-touch consolidation boxes (<=5.5% range over 16 bars with
        near-zero net drift and both ceiling & floor tested >=2x, e.g. CTUM 1D/4H 16.55-17.40).
    """
    if tf_code == "1W":
        return None
    win = 16 if tf_code == "1D" else 14
    if len(closes) < win + 2:
        return None
    seg = closes[-win:]
    hi_v = float(np.max(seg))
    lo_v = float(np.min(seg))
    rng = hi_v - lo_v
    if lo_v <= 0 or rng <= 0:
        return None
    span_pct = rng / lo_v
    mid1 = float(np.mean(seg[: win // 2]))
    mid2 = float(np.mean(seg[win // 2 :]))
    drift = abs(mid2 - mid1) / max(rng, 1e-6)

    max_flat_span = 0.024 if tf_code == "1D" else 0.022
    is_ultra_flat = (span_pct <= max_flat_span and drift <= 0.28)

    # Tight horizontal box (up to 5.5% span) with flat drift, zero breakout, and >=2 upper + >=2 lower tests
    last_c = float(seg[-1])
    net_move = abs(last_c - float(seg[0])) / max(rng, 1e-6)
    inside_box = (lo_v + 0.12 * rng) <= last_c <= (hi_v - 0.12 * rng)
    upper_tests = int(np.sum(seg >= (hi_v - 0.28 * rng)))
    lower_tests = int(np.sum(seg <= (lo_v + 0.28 * rng)))
    is_tight_box = (
        span_pct <= 0.055
        and drift <= 0.20
        and net_move <= 0.35
        and inside_box
        and upper_tests >= 2
        and lower_tests >= 2
    )

    if not (is_ultra_flat or is_tight_box):
        return None

    base_idx = len(closes) - win
    hi_i = base_idx + int(np.argmax(seg))
    lo_i = base_idx + int(np.argmin(seg))
    return (
        SwingPivot(hi_i, int(times[hi_i]), hi_v, "HIGH", "RH"),
        SwingPivot(lo_i, int(times[lo_i]), lo_v, "LOW", "RL"),
    )


def _detect_ranging_box_core(
    pivots: List[SwingPivot],
    last_close: float,
    n_bars: int,
    structure: str,
    key_high: Optional[SwingPivot],
    key_low: Optional[SwingPivot],
    tf_code: str,
) -> Optional[Tuple[SwingPivot, SwingPivot]]:
    if tf_code == "1W" or len(pivots) < 6 or last_close <= 0:
        return None

    # Do not override a brand-new impulse breakout on the live/previous bar
    kl_age = (n_bars - 1 - key_low.index) if key_low is not None else 999
    kh_age = (n_bars - 1 - key_high.index) if key_high is not None else 999
    anchor_idx = max(
        key_low.index if key_low is not None else 0,
        key_high.index if key_high is not None else 0,
    )
    piv_after = sum(1 for p in pivots if p.index > anchor_idx)
    if min(kl_age, kh_age) <= 1 and piv_after == 0:
        return None

    rp = pivots[-8:]
    hi_pivs = [p for p in rp if p.kind == "HIGH"]
    lo_pivs = [p for p in rp if p.kind == "LOW"]
    if len(hi_pivs) < 3 or len(lo_pivs) < 3:
        return None

    hi_prices = [p.price for p in hi_pivs]
    lo_prices = [p.price for p in lo_pivs]
    b_hi = max(hi_prices)
    b_lo = min(lo_prices)
    b_rng = b_hi - b_lo
    if b_lo <= 0 or b_rng <= 0:
        return None

    span_pct = b_rng / b_lo
    if span_pct > 0.20:
        return None

    # Price must still be inside the horizontal box (not broken out)
    if last_close < b_lo * 0.992 or last_close > b_hi * 1.008:
        return None

    # Clean horizontal channel: every recent swing high sits comfortably above every swing low
    ovlp = (min(hi_prices) - max(lo_prices)) / b_rng
    if ovlp < 0.25:
        return None

    # Flat ceiling & flat floor
    h_spr = (max(hi_prices) - min(hi_prices)) / b_rng
    l_spr = (max(lo_prices) - min(lo_prices)) / b_rng
    flat_bounds = (h_spr <= 0.40 and l_spr <= 0.45) or (
        min(h_spr, l_spr) <= 0.22 and max(h_spr, l_spr) <= 0.55
    )
    if not flat_bounds:
        return None

    # Negligible net directional drift between first half and second half of the box
    mid1 = (float(np.mean(hi_prices[:2])) + float(np.mean(lo_prices[:2]))) / 2.0
    mid2 = (float(np.mean(hi_prices[-2:])) + float(np.mean(lo_prices[-2:]))) / 2.0
    drift = abs(mid2 - mid1) / b_rng
    if drift > 0.15:
        return None

    rh_src = max(hi_pivs, key=lambda x: (x.price, x.index))
    rl_src = min(lo_pivs, key=lambda x: (x.price, -x.index))
    range_high = SwingPivot(rh_src.index, rh_src.timestamp, rh_src.price, "HIGH", "RH")
    range_low = SwingPivot(rl_src.index, rl_src.timestamp, rl_src.price, "LOW", "RL")
    return range_high, range_low


def analyze_timeframe_df(df: pd.DataFrame, tf_code: str) -> TimeframeStructure:
    """
    Classify a single timeframe DataFrame using a Dual-Layer (Primary + Internal)
    Forward-Walking Market Structure State Machine (Dow Theory / BOS + CHoCH):
      1. Uses a deep lookback window (520-600 bars) with the ATR-adaptive ZigZag detector
         to locate the established macro HH/HL (bullish) or LH/LL (bearish) structure.
      2. Walks FORWARD through every primary swing, then walks any developing internal
         sub-swings after the last confirmed primary pivot, and finally walks bar-by-bar
         right up to the live candle:
         - In BULLISH: new HH advances `key_high` and trails protected `key_low` (HL) upward.
           Internal pullbacks inside `[key_low, key_high]` remain BULLISH (pullback) unless
           either (a) a candle closes below protected `key_low` (Bearish CHoCH), or
           (b) a close-confirmed internal `LH -> LL` reversal sequence breaks the pullback low.
         - In BEARISH: new LL advances `key_low` and trails protected `key_high` (LH) downward.
           Internal bounces inside `[key_low, key_high]` remain BEARISH (correction) unless
           either (a) a candle closes above protected `key_high` (Bullish CHoCH), or
           (b) a close-confirmed internal `HL -> HH` reversal sequence breaks the bounce high.
      3. Separately tracks the live internal sub-structure (`internal_structure`,
         `internal_pivots`, `live_pivot`) so Daily and lower timeframes (4H/2H/1H) never
         skip developing internal legs.
    """
    tf_label = TF_CODE_TO_LABEL.get(tf_code, tf_code)
    if df is None or len(df) < 20:
        return TimeframeStructure(
            tf_label=tf_label,
            tf_code=tf_code,
            structure="RANGING",
            pullback=False,
            state=RANGE,
            bar_count=0 if df is None else len(df),
        )

    lookback = TF_LOOKBACK_BARS.get(tf_code, 600)
    # Pure Close-Line Turn Replication across ALL 5 timeframes (1W / 1D / 4H / 2H / 1H):
    #   - Replicates exact peaks & valleys of the Close Line Chart (no coarse ZigZag cutting
    #     straight across multi-week LH->LL reversals or internal turns, no min_bars delay).
    #   - Calibrated via 8-ticker historical backtest (1W: 2.5%, 1D: 1.5%, 4H: 1.0%, 2H: 0.8%, 1H: 0.6%).
    pivots, live_dir, live_ext_idx, live_ext_price = _detect_line_chart_turns(
        df, tf_code=tf_code, lookback=lookback
    )
    int_pivots, int_live_dir, int_live_idx, int_live_price = _detect_line_chart_turns(
        df,
        tf_code=tf_code,
        lookback=min(lookback, 260),
        min_pct_override=LINE_INTERNAL_NOISE_PCT.get(tf_code, 0.004),
    )
    last_close = float(df["close"].iloc[-1])

    highs_p = [p for p in pivots if p.kind == "HIGH"]
    lows_p = [p for p in pivots if p.kind == "LOW"]
    if len(highs_p) < 2 or len(lows_p) < 2:
        return TimeframeStructure(
            tf_label=tf_label,
            tf_code=tf_code,
            structure="RANGING",
            pullback=False,
            state=RANGE,
            pivots=pivots,
            last_close=last_close,
            key_high=highs_p[-1] if highs_p else None,
            key_low=lows_p[-1] if lows_p else None,
            bar_count=len(df),
            internal_pivots=int_pivots,
        )

    # Use close-price series (Line Graph) for all structural swing levels so
    # HH/HL/LH/LL, BOS, CHoCH, and trailing invalidation levels match the clean Close Line.
    closes = df["close"].to_numpy(dtype=float)
    highs = closes
    lows = closes
    times = (pd.to_datetime(df["time"]).astype("datetime64[ns]").astype("int64") // 10**9).to_numpy()

    structure = "RANGING"
    key_high: Optional[SwingPivot] = None
    key_low: Optional[SwingPivot] = None

    prev_h: Optional[SwingPivot] = None
    last_h: Optional[SwingPivot] = None
    prev_l: Optional[SwingPivot] = None
    last_l: Optional[SwingPivot] = None

    # Track internal pullback/bounce structure inside [key_low, key_high]
    pb_low: Optional[SwingPivot] = None
    pb_lh: Optional[SwingPivot] = None
    pb_high: Optional[SwingPivot] = None
    pb_hl: Optional[SwingPivot] = None

    # Tight close-line break threshold on 1D/4H/2H/1H (0.05%) so real close breaks
    # (e.g. KEGN 4H 9.46 < 9.48, OCH 2H 8.98 < 9.00) trigger CHoCH immediately;
    # 1W keeps a 0.2% buffer against minor weekly noise.
    eps = 0.002 if tf_code == "1W" else 0.0005
    hi_mul = 1.0 + eps
    lo_mul = 1.0 - eps

    # 1. Walk forward across all confirmed primary ZigZag pivots
    for p in pivots:
        (
            structure,
            key_high,
            key_low,
            prev_h,
            last_h,
            prev_l,
            last_l,
            pb_low,
            pb_lh,
            pb_high,
            pb_hl,
        ) = _step_structure_pivot(
            p,
            structure,
            key_high,
            key_low,
            prev_h,
            last_h,
            prev_l,
            last_l,
            pb_low,
            pb_lh,
            pb_high,
            pb_hl,
            highs,
            lows,
            closes,
            times,
            eps=eps,
        )

    # 1b. Stale-leg re-anchoring across ALL timeframes (including 1W & 1D):
    #     If >= 8 confirmed line-chart turns have printed strictly AFTER an ancient [key_low, key_high]
    #     anchor without breaking out (e.g. DTK 1D, SASN 1W, NBV 4H), re-walk strictly on the turns
    #     AFTER `anchor_idx` so the re-walk cannot re-latch onto the stale 4-month-old leg.
    stale_turn_limit = 8
    if key_high is not None and key_low is not None:
        anchor_idx = max(key_high.index, key_low.index)
        after_pivs = [p for p in pivots if p.index > anchor_idx]
        if len(after_pivs) >= stale_turn_limit:
            r_struct = "RANGING"
            r_kh = r_kl = r_ph = r_lh = r_pl = r_ll = None
            r_pbl = r_pblh = r_pbh = r_pbhl = None
            walk_slice = after_pivs[-16:]
            for p in walk_slice:
                (
                    r_struct,
                    r_kh,
                    r_kl,
                    r_ph,
                    r_lh,
                    r_pl,
                    r_ll,
                    r_pbl,
                    r_pblh,
                    r_pbh,
                    r_pbhl,
                ) = _step_structure_pivot(
                    p,
                    r_struct,
                    r_kh,
                    r_kl,
                    r_ph,
                    r_lh,
                    r_pl,
                    r_ll,
                    r_pbl,
                    r_pblh,
                    r_pbh,
                    r_pbhl,
                    highs,
                    lows,
                    closes,
                    times,
                    eps=eps,
                )
            if r_kh is not None and r_kl is not None:
                (
                    structure,
                    key_high,
                    key_low,
                    prev_h,
                    last_h,
                    prev_l,
                    last_l,
                    pb_low,
                    pb_lh,
                    pb_high,
                    pb_hl,
                ) = (
                    r_struct,
                    r_kh,
                    r_kl,
                    r_ph,
                    r_lh,
                    r_pl,
                    r_ll,
                    r_pbl,
                    r_pblh,
                    r_pbh,
                    r_pbhl,
                )

    # 2. Walk confirmed internal close-line turns after the last primary pivot on intraday TFs
    #    (4H / 2H / 1H) so clean developing internal HL->HH breakouts (e.g. SCOM/ABSA) and
    #    LH->LL breakdowns (e.g. NSE) update structure immediately instead of lagging behind.
    last_primary_idx = pivots[-1].index if pivots else -1
    tail_int_pivots = [p for p in int_pivots if p.index > last_primary_idx] if tf_code in ("4H", "2H", "1H") else []
    for p in tail_int_pivots:
        (
            structure,
            key_high,
            key_low,
            prev_h,
            last_h,
            prev_l,
            last_l,
            pb_low,
            pb_lh,
            pb_high,
            pb_hl,
        ) = _step_structure_pivot(
            p,
            structure,
            key_high,
            key_low,
            prev_h,
            last_h,
            prev_l,
            last_l,
            pb_low,
            pb_lh,
            pb_high,
            pb_hl,
            highs,
            lows,
            closes,
            times,
            eps=eps,
        )
    last_walked_idx = tail_int_pivots[-1].index if tail_int_pivots else last_primary_idx

    # Fallback if no clean HH/HL or LH/LL pair ever occurred in the window
    if key_high is None:
        key_high = highs_p[-1]
    if key_low is None:
        key_low = lows_p[-1]

    # 3. Walk forward bar-by-bar from the last walked pivot to the LIVE current candle
    _, base_min_pct, _ = TF_ZIGZAG_PARAMS.get(tf_code, (1.25, 0.010, 1))
    trail_retrace = max(base_min_pct * 0.65, 0.004)
    start_bar = last_walked_idx + 1
    for i in range(max(0, start_bar), len(df)):
        c_i = float(closes[i])
        h_i = float(highs[i])
        l_i = float(lows[i])
        if structure == "BULLISH" and key_high is not None and key_low is not None:
            if c_i > key_high.price * hi_mul:
                seg_start = min(key_high.index + 1, i)
                seg_lows = lows[seg_start : i + 1]
                hl_idx = seg_start + int(np.argmin(seg_lows))
                if float(lows[hl_idx]) < key_high.price * (1.0 - trail_retrace):
                    key_low = SwingPivot(hl_idx, int(times[hl_idx]), float(lows[hl_idx]), "LOW", "HL")
                key_high = SwingPivot(i, int(times[i]), h_i, "HIGH", "HH")
                pb_low = pb_lh = None
            elif h_i > key_high.price and pb_low is None:
                # Keep active HH anchored to the true impulse swing high
                key_high = SwingPivot(i, int(times[i]), h_i, "HIGH", "HH")
            elif c_i < key_low.price * lo_mul:
                structure = "BEARISH"
                if pb_lh is not None and pb_lh.index >= key_high.index:
                    key_high = SwingPivot(pb_lh.index, pb_lh.timestamp, pb_lh.price, "HIGH", "LH")
                else:
                    seg_highs = highs[key_low.index : i + 1]
                    lh_idx = key_low.index + int(np.argmax(seg_highs))
                    key_high = SwingPivot(lh_idx, int(times[lh_idx]), float(highs[lh_idx]), "HIGH", "LH")
                key_low = SwingPivot(i, int(times[i]), l_i, "LOW", "LL")
                pb_high = pb_hl = None
            elif pb_low is not None and pb_lh is not None and c_i < pb_low.price * lo_mul:
                structure = "BEARISH"
                key_high = SwingPivot(pb_lh.index, pb_lh.timestamp, pb_lh.price, "HIGH", "LH")
                key_low = SwingPivot(i, int(times[i]), l_i, "LOW", "LL")
                pb_high = pb_hl = None
        elif structure == "BEARISH" and key_high is not None and key_low is not None:
            if c_i < key_low.price * lo_mul:
                seg_start = min(key_low.index + 1, i)
                seg_highs = highs[seg_start : i + 1]
                lh_idx = seg_start + int(np.argmax(seg_highs))
                if float(highs[lh_idx]) > key_low.price * (1.0 + trail_retrace):
                    key_high = SwingPivot(lh_idx, int(times[lh_idx]), float(highs[lh_idx]), "HIGH", "LH")
                key_low = SwingPivot(i, int(times[i]), l_i, "LOW", "LL")
                pb_high = pb_hl = None
            elif l_i < key_low.price and pb_high is None:
                key_low = SwingPivot(i, int(times[i]), l_i, "LOW", "LL")
            elif c_i > key_high.price * hi_mul:
                structure = "BULLISH"
                if pb_hl is not None and pb_hl.index >= key_low.index:
                    key_low = SwingPivot(pb_hl.index, pb_hl.timestamp, pb_hl.price, "LOW", "HL")
                else:
                    seg_lows = lows[key_high.index : i + 1]
                    hl_idx = key_high.index + int(np.argmin(seg_lows))
                    key_low = SwingPivot(hl_idx, int(times[hl_idx]), float(lows[hl_idx]), "LOW", "HL")
                key_high = SwingPivot(i, int(times[i]), h_i, "HIGH", "HH")
                pb_low = pb_lh = None
            elif pb_high is not None and pb_hl is not None and c_i > pb_high.price * hi_mul:
                structure = "BULLISH"
                key_low = SwingPivot(pb_hl.index, pb_hl.timestamp, pb_hl.price, "LOW", "HL")
                key_high = SwingPivot(i, int(times[i]), h_i, "HIGH", "HH")
                pb_low = pb_lh = None
        elif structure == "RANGING" and key_high is not None and key_low is not None:
            if c_i > key_high.price * hi_mul:
                structure = "BULLISH"
                key_high = SwingPivot(i, int(times[i]), h_i, "HIGH", "HH")
            elif c_i < key_low.price * lo_mul:
                structure = "BEARISH"
                key_low = SwingPivot(i, int(times[i]), l_i, "LOW", "LL")

    # 3b. Sideways/Box (RANGING) detection:
    #     1) Ultra-tight flat pinned channels (<=2.2% range over 14-16 bars with no drift)
    #     2) Multi-swing horizontal box on macro ZigZag or line-chart turns (when no fresh breakout)
    if tf_code != "1W":
        flat_box = _detect_flat_channel_range(closes, times, tf_code)
        if flat_box is not None:
            key_high, key_low = flat_box
            structure = "RANGING"
        else:
            kl_age_now = (len(df) - 1 - key_low.index) if key_low is not None else 999
            kh_age_now = (len(df) - 1 - key_high.index) if key_high is not None else 999
            if min(kl_age_now, kh_age_now) >= 2:
                macro_pivots, _, _, _ = _detect_zigzag_state(
                    df, tf_code=tf_code, lookback=lookback, sensitivity=1.0, params_map=TF_ZIGZAG_PARAMS
                )
                ranging_box = _detect_ranging_box(
                    pivots=macro_pivots,
                    last_close=last_close,
                    n_bars=len(df),
                    structure=structure,
                    key_high=key_high,
                    key_low=key_low,
                    tf_code=tf_code,
                )
                if ranging_box is None:
                    ranging_box = _detect_ranging_box(
                        pivots=pivots,
                        last_close=last_close,
                        n_bars=len(df),
                        structure=structure,
                        key_high=key_high,
                        key_low=key_low,
                        tf_code=tf_code,
                    )
                if ranging_box is not None:
                    key_high, key_low = ranging_box
                    structure = "RANGING"

    # 4. Classify the recent internal sub-structure separately for diagnostic clarity & pullback sensitivity
    internal_structure = "RANGING"
    if len(int_pivots) >= 4:
        i_struct = "RANGING"
        i_kh = i_kl = i_ph = i_lh = i_pl = i_ll = i_pbl = i_pblh = i_pbh = i_pbhl = None
        for p in int_pivots[-24:]:
            (
                i_struct,
                i_kh,
                i_kl,
                i_ph,
                i_lh,
                i_pl,
                i_ll,
                i_pbl,
                i_pblh,
                i_pbh,
                i_pbhl,
            ) = _step_structure_pivot(
                p,
                i_struct,
                i_kh,
                i_kl,
                i_ph,
                i_lh,
                i_pl,
                i_ll,
                i_pbl,
                i_pblh,
                i_pbh,
                i_pbhl,
                highs,
                lows,
                closes,
                times,
            )
        if i_struct == "BULLISH" and i_kl is not None and last_close < i_kl.price * 0.997:
            i_struct = "BEARISH"
        elif i_struct == "BEARISH" and i_kh is not None and last_close > i_kh.price * 1.003:
            i_struct = "BULLISH"
        internal_structure = i_struct

    # Track the developing live pivot extremum after the last confirmed pivot
    live_pivot: Optional[SwingPivot] = None
    ref_dir, ref_idx, ref_px = (
        (int_live_dir, int_live_idx, int_live_price)
        if tail_int_pivots
        else (live_dir, live_ext_idx, live_ext_price)
    )
    last_confirmed_idx = tail_int_pivots[-1].index if tail_int_pivots else last_primary_idx
    if ref_dir in (1, -1) and ref_idx > last_confirmed_idx and 0 <= ref_idx < len(df):
        live_pivot = SwingPivot(
            index=ref_idx,
            timestamp=int(times[ref_idx]),
            price=float(ref_px),
            kind="HIGH" if ref_dir == 1 else "LOW",
            label="H*" if ref_dir == 1 else "L*",
        )

    # 5. Pullback / bounce detection inside the active structural leg [key_low, key_high]
    pullback = False
    ema10 = float(df["close"].ewm(span=10, adjust=False).mean().iloc[-1])
    leg_range = abs(key_high.price - key_low.price) if (key_high and key_low) else 0.0

    if structure == "BULLISH" and key_high is not None and leg_range > 0:
        retrace = (key_high.price - last_close) / leg_range
        if last_close < key_high.price and (
            retrace >= 0.20 or last_close < ema10 or internal_structure == "BEARISH"
        ):
            pullback = True
    elif structure == "BEARISH" and key_low is not None and leg_range > 0:
        bounce = (last_close - key_low.price) / leg_range
        if last_close > key_low.price and (
            bounce >= 0.20 or last_close > ema10 or internal_structure == "BULLISH"
        ):
            pullback = True

    # 6. Find the strongest Area of Interest (AOI / S&R Polarity Flip line) strictly between key_low & key_high
    aoi_info = (
        find_aoi_level(df, float(key_low.price), float(key_high.price))
        if (key_low is not None and key_high is not None and key_high.price > key_low.price)
        else None
    )

    state = classify(structure, pullback)
    return TimeframeStructure(
        tf_label=tf_label,
        tf_code=tf_code,
        structure=structure,
        pullback=pullback,
        state=state,
        pivots=pivots,
        last_close=last_close,
        key_high=key_high,
        key_low=key_low,
        bar_count=len(df),
        aoi=aoi_info,
        internal_pivots=tail_int_pivots,
        internal_structure=internal_structure,
        live_pivot=live_pivot,
    )


# ----------------------------------------------------------------------
# Exact Pairwise & Overall Synthesis from user's trading.py
# ----------------------------------------------------------------------
class StructureInterpreter:
    """Nested-fractal top-down interpreter adapted directly from user's trading.py."""

    def __init__(self, analyses: Dict[str, TimeframeStructure]) -> None:
        self.analyses = analyses
        self.state: Dict[str, str] = {
            tf: analyses[tf].state if tf in analyses else RANGE
            for tf in TIMEFRAME_ORDER
        }

    def pair_text(self, htf: str, htf_state: str, ltf: str, ltf_state: str) -> str:
        h, l = htf_state, ltf_state

        # BULL_IMPULSE as parent
        if h == BULL_IMPULSE and l == BULL_IMPULSE:
            return (
                f"Full alignment: {ltf} is trending bullish in lockstep with {htf}'s "
                f"clean bullish impulse. Both timeframes are actively pushing the same "
                f"direction with no correction in the way."
            )
        if h == BULL_IMPULSE and l == BULL_CORRECTION:
            return (
                f"{htf} shows a clean bullish impulse with no pullback registered yet, "
                f"but {ltf} is already dipping. Normal internal noise building {htf}'s next "
                f"higher low unless {ltf} flips bearish."
            )
        if h == BULL_IMPULSE and l == BEAR_IMPULSE:
            return (
                f"Early warning: {htf} still shows an intact bullish impulse, but {ltf} "
                f"has already flipped bearish. Often the FIRST visible sign that a deeper "
                f"correction is starting before {htf} confirms pullback=YES."
            )
        if h == BULL_IMPULSE and l == BEAR_CORRECTION:
            return (
                f"{htf} is impulsively bullish, and {ltf}'s bearish structure is bouncing now. "
                f"Watch for {ltf} to flip fully bullish to realign with {htf}."
            )
        if h == BULL_IMPULSE and l == RANGE:
            return (
                f"{htf} is impulsively bullish while {ltf} is basing/consolidating. "
                f"A break above the {ltf} range confirms {htf}'s trend resuming; a break down "
                f"warns of a pullback."
            )

        # BULL_CORRECTION as parent
        if h == BULL_CORRECTION and l == BULL_IMPULSE:
            return (
                f"Notable: {htf} is pulling back, yet {ltf} is already back to a full bullish impulse. "
                f"Early bullish tell that {htf}'s dip is shallow and may be finishing early."
            )
        if h == BULL_CORRECTION and l == BULL_CORRECTION:
            return (
                f"{htf} and {ltf} are BOTH pulling back within bullish structures. "
                f"More synchronized/deeper correction — wait for {ltf} to print a new higher high."
            )
        if h == BULL_CORRECTION and l == BEAR_IMPULSE:
            return (
                f"TEXTBOOK NESTED PULLBACK: {htf}'s bullish pullback IS {ltf}'s bearish trend. "
                f"Track each Lower High on {ltf}: if successive swings get shallower, momentum is "
                f"fading and {htf}'s uptrend is ready to reassert; deeper Lower Lows warn of a deeper pullback."
            )
        if h == BULL_CORRECTION and l == BEAR_CORRECTION:
            return (
                f"{htf} is pulling back and {ltf}'s bearish leg is itself bouncing. "
                f"First flicker of {htf}'s trend reasserting — watch for {ltf} to break its LH and flip bullish."
            )
        if h == BULL_CORRECTION and l == RANGE:
            return (
                f"{htf} is pulling back while {ltf} stalled into a range. "
                f"Break up supports {htf}'s trend resuming; break down means pullback still has room."
            )

        # BEAR_IMPULSE as parent
        if h == BEAR_IMPULSE and l == BEAR_IMPULSE:
            return (
                f"Full alignment: {ltf} is trending bearish in lockstep with {htf}'s "
                f"clean bearish impulse — strongest downside continuation read."
            )
        if h == BEAR_IMPULSE and l == BEAR_CORRECTION:
            return (
                f"{htf} is impulsively bearish while {ltf} is bouncing. Normal internal bounce "
                f"building {htf}'s next Lower High unless {ltf} flips bullish."
            )
        if h == BEAR_IMPULSE and l == BULL_IMPULSE:
            return (
                f"Early warning: {htf} still shows an intact bearish impulse, but {ltf} has flipped "
                f"bullish. First visible sign a relief rally on {htf} may be starting."
            )
        if h == BEAR_IMPULSE and l == BULL_CORRECTION:
            return (
                f"{htf} is impulsively bearish and {ltf}'s bullish leg is now dipping. "
                f"Watch for {ltf} to flip fully bearish to realign with {htf}."
            )
        if h == BEAR_IMPULSE and l == RANGE:
            return (
                f"{htf} is impulsively bearish while {ltf} is basing. "
                f"Break down confirms {htf}'s downtrend resuming; break up warns of a relief rally."
            )

        # BEAR_CORRECTION as parent
        if h == BEAR_CORRECTION and l == BEAR_IMPULSE:
            return (
                f"Notable: {htf} is bouncing, yet {ltf} is already back to a full bearish impulse. "
                f"Early bearish tell that {htf}'s relief rally is shallow and fading."
            )
        if h == BEAR_CORRECTION and l == BEAR_CORRECTION:
            return (
                f"{htf} and {ltf} are BOTH bouncing inside bearish structures. "
                f"Wait for {ltf} to print a new Lower Low before treating the bounce as over."
            )
        if h == BEAR_CORRECTION and l == BULL_IMPULSE:
            return (
                f"TEXTBOOK NESTED PULLBACK (Bearish): {htf}'s relief rally IS {ltf}'s bullish trend. "
                f"Track each Higher Low on {ltf}: weakening swings signal {htf}'s downtrend resuming; "
                f"stronger Higher Highs warn the bounce has further to run."
            )
        if h == BEAR_CORRECTION and l == BULL_CORRECTION:
            return (
                f"{htf} is bouncing and {ltf}'s bullish leg is now dipping. "
                f"First flicker of {htf}'s downtrend reasserting — watch for {ltf} to flip bearish."
            )
        if h == BEAR_CORRECTION and l == RANGE:
            return (
                f"{htf} is bouncing while {ltf} stalled into a range. "
                f"Break down supports {htf}'s downtrend resuming; break up extends the bounce."
            )

        # RANGE as parent
        if h == RANGE and l in (BULL_IMPULSE, BULL_CORRECTION):
            return (
                f"{htf} is ranging while {ltf} is bullish underneath — likely an internal swing "
                f"inside {htf}'s range until {htf} breaks its Range High."
            )
        if h == RANGE and l in (BEAR_IMPULSE, BEAR_CORRECTION):
            return (
                f"{htf} is ranging while {ltf} is bearish underneath — likely an internal swing "
                f"inside {htf}'s range until {htf} breaks its Range Low."
            )
        if h == RANGE and l == RANGE:
            return (
                f"Both {htf} and {ltf} are directionless — no trend edge here; wait for a range breakout."
            )

        return f"({htf} -> {ltf}: unclassified)"

    def overall_bias(self) -> Tuple[str, str, str, float]:
        weights = {"Weekly": 3.0, "Daily": 2.0, "4H": 1.5, "2H": 1.0, "1H": 0.5}
        score = 0.0
        for tf, w in weights.items():
            s = self.state.get(tf, RANGE)
            if s in (BULL_IMPULSE, BULL_CORRECTION):
                score += w
            elif s in (BEAR_IMPULSE, BEAR_CORRECTION):
                score -= w

        max_score = sum(weights.values())  # 8.0
        pct = score / max_score

        if pct >= 0.5:
            return ("BUY", "HIGH", f"Weighted score {score:+.1f}/{max_score:.1f} — strongly bullish across timeframes.", score)
        if pct >= 0.2:
            return ("BUY", "MEDIUM", f"Weighted score {score:+.1f}/{max_score:.1f} — leans bullish overall.", score)
        if pct > -0.2:
            return ("NEUTRAL", "LOW", f"Weighted score {score:+.1f}/{max_score:.1f} — mixed, no clear edge.", score)
        if pct > -0.5:
            return ("SELL", "MEDIUM", f"Weighted score {score:+.1f}/{max_score:.1f} — leans bearish overall.", score)
        return ("SELL", "HIGH", f"Weighted score {score:+.1f}/{max_score:.1f} — strongly bearish across timeframes.", score)

    def build_report(self, symbol: str) -> Dict[str, Any]:
        bias, confidence, headline, score = self.overall_bias()
        rows = []
        for tf in TIMEFRAME_ORDER:
            a = self.analyses.get(tf)
            rows.append(
                {
                    "tf": tf,
                    "code": TF_LABEL_TO_CODE[tf],
                    "structure": a.structure if a else "RANGING",
                    "internal_structure": a.internal_structure if a else "RANGING",
                    "pullback": "YES" if (a and a.pullback) else "NO",
                    "state": a.state if a else RANGE,
                    "state_label": STATE_LABELS.get(a.state if a else RANGE, "Ranging"),
                    "bars": a.bar_count if a else 0,
                }
            )

        pairs = []
        for i in range(len(TIMEFRAME_ORDER) - 1):
            htf, ltf = TIMEFRAME_ORDER[i], TIMEFRAME_ORDER[i + 1]
            pairs.append(
                {
                    "pair": f"{htf} → {ltf}",
                    "text": self.pair_text(htf, self.state[htf], ltf, self.state[ltf]),
                }
            )

        # Build actionable "Where to Buy" Trade Plan using Daily (execution) + Weekly (HTF context)
        exec_tf = self.analyses.get("Daily") or self.analyses.get("Weekly")
        htf_tf = self.analyses.get("Weekly")
        trade_plan = compute_buy_plan(exec_tf, htf_analysis=htf_tf, score=score) if exec_tf else {}

        return {
            "symbol": symbol,
            "bias": bias,
            "confidence": confidence,
            "score": score,
            "headline": headline,
            "trade_plan": trade_plan,
            "rows": rows,
            "pairs": pairs,
        }


# ----------------------------------------------------------------------
# Area of Interest (AOI — S&R Polarity Flip) & "Where to Buy" Trade Plan
# ----------------------------------------------------------------------
def find_aoi_level(
    df: pd.DataFrame,
    lo: float,
    hi: float,
    lookback: int = 320,
) -> Optional[Dict[str, Any]]:
    """
    Detect the strongest Area of Interest (AOI / Support-Resistance Polarity Flip level)
    strictly between the recent structural `lo` (HL/LL) and `hi` (HH/LH):
      - When price is ABOVE the AOI, it bounces UP off it (support).
      - When price is BELOW the AOI, it bounces DOWN off it (resistance).
    Prioritizes levels with proven reactions from BOTH sides (`support_bounces >= 1` and
    `resistance_bounces >= 1`) plus recency weighting.
    """
    if df is None or len(df) < 30 or hi <= lo:
        return None

    sub = df.tail(lookback).reset_index(drop=True)
    n = len(sub)
    highs = sub["high"].to_numpy(dtype=float)
    lows = sub["low"].to_numpy(dtype=float)
    closes = sub["close"].to_numpy(dtype=float)

    prev_c = np.roll(closes, 1)
    prev_c[0] = closes[0]
    tr = np.maximum(
        highs - lows,
        np.maximum(np.abs(highs - prev_c), np.abs(lows - prev_c)),
    )
    atr14 = float(pd.Series(tr).ewm(alpha=1.0 / 14.0, adjust=False).mean().iloc[-1])

    leg = hi - lo
    min_lvl = lo + 0.10 * leg
    max_lvl = hi - 0.10 * leg
    if max_lvl <= min_lvl:
        return None

    # Identify local swing rejections (price bounced DOWN) & local support bounces (price bounced UP)
    res_touches: List[Tuple[int, float]] = []
    sup_touches: List[Tuple[int, float]] = []
    for i in range(2, n - 2):
        hi_i = float(highs[i])
        lo_i = float(lows[i])
        if hi_i >= float(np.max(highs[i - 2 : i + 3])) and float(closes[i + 1]) < hi_i:
            if min_lvl <= hi_i <= max_lvl:
                res_touches.append((i, hi_i))
        if lo_i <= float(np.min(lows[i - 2 : i + 3])) and float(closes[i + 1]) > lo_i:
            if min_lvl <= lo_i <= max_lvl:
                sup_touches.append((i, lo_i))

    best: Optional[Dict[str, Any]] = None
    best_score = -1.0

    if res_touches or sup_touches:
        grid = np.linspace(min_lvl, max_lvl, 36).tolist()
        candidates = sorted(set([round(p, 4) for _, p in (res_touches + sup_touches)] + grid))

        for lvl in candidates:
            tol = max(0.35 * atr14, 0.010 * lvl)

            sup_bars: List[int] = []
            for idx, p in sup_touches:
                if abs(p - lvl) <= tol and float(closes[idx]) >= (lvl - 0.5 * tol):
                    if not sup_bars or (idx - sup_bars[-1]) >= 5:
                        sup_bars.append(idx)

            res_bars: List[int] = []
            for idx, p in res_touches:
                if abs(p - lvl) <= tol and float(closes[idx]) <= (lvl + 0.5 * tol):
                    if not res_bars or (idx - res_bars[-1]) >= 5:
                        res_bars.append(idx)

            n_sup = len(sup_bars)
            n_res = len(res_bars)
            if n_sup == 0 and n_res == 0:
                continue

            recency = sum(0.5 + 0.5 * (b / n) for b in (sup_bars + res_bars))
            is_flip = (n_sup >= 1 and n_res >= 1)
            flip_bonus = (min(n_sup, n_res) * 4.5 + 3.0) if is_flip else 0.0
            rel_pos = (lvl - lo) / leg
            center_bonus = 1.0 - abs(rel_pos - 0.45)

            sc = flip_bonus + recency + center_bonus
            if sc > best_score:
                best_score = sc
                half_band = min(max(0.30 * atr14, 0.012 * lvl), 0.09 * leg)
                best = {
                    "aoi_price": round(float(lvl), 2),
                    "zone_low": round(max(lo * 1.005, float(lvl) - half_band), 2),
                    "zone_high": round(min(hi * 0.995, float(lvl) + half_band), 2),
                    "support_bounces": n_sup,
                    "resistance_bounces": n_res,
                    "is_flip": is_flip,
                }

    # Fallback 1: 3-bar local peaks/valleys & close turns across wider history (tight/recent legs)
    if best is None:
        sub_wide = df.tail(max(lookback, 520)).reset_index(drop=True)
        nw = len(sub_wide)
        hw = sub_wide["high"].to_numpy(dtype=float)
        lw = sub_wide["low"].to_numpy(dtype=float)
        cw = sub_wide["close"].to_numpy(dtype=float)
        r_fb: List[Tuple[int, float]] = []
        s_fb: List[Tuple[int, float]] = []
        for i in range(1, nw - 1):
            hi_i, lo_i, cl_i = float(hw[i]), float(lw[i]), float(cw[i])
            if hi_i >= float(hw[i - 1]) and hi_i >= float(hw[i + 1]) and float(cw[i + 1]) <= hi_i:
                if min_lvl <= hi_i <= max_lvl:
                    r_fb.append((i, hi_i))
            if lo_i <= float(lw[i - 1]) and lo_i <= float(lw[i + 1]) and float(cw[i + 1]) >= lo_i:
                if min_lvl <= lo_i <= max_lvl:
                    s_fb.append((i, lo_i))
            if min_lvl <= cl_i <= max_lvl:
                if cl_i > float(cw[i - 1]) and cl_i >= float(cw[i + 1]):
                    r_fb.append((i, cl_i))
                elif cl_i < float(cw[i - 1]) and cl_i <= float(cw[i + 1]):
                    s_fb.append((i, cl_i))

        if r_fb or s_fb:
            grid_fb = np.linspace(min_lvl, max_lvl, 24).tolist()
            cands_fb = sorted(set([round(p, 4) for _, p in (r_fb + s_fb)] + grid_fb))
            fb_score = -1.0
            for lvl in cands_fb:
                tol = max(0.35 * atr14, 0.010 * lvl)
                sb: List[int] = []
                for idx, p in s_fb:
                    if abs(p - lvl) <= tol and (not sb or (idx - sb[-1]) >= 2):
                        sb.append(idx)
                rb: List[int] = []
                for idx, p in r_fb:
                    if abs(p - lvl) <= tol and (not rb or (idx - rb[-1]) >= 2):
                        rb.append(idx)
                ns, nr = len(sb), len(rb)
                if ns == 0 and nr == 0:
                    continue
                is_flip = (ns >= 1 and nr >= 1)
                sc = (
                    (min(ns, nr) * 4.5 + 3.0 if is_flip else 0.0)
                    + sum(0.5 + 0.5 * (b / nw) for b in (sb + rb))
                    + (1.0 - abs(((lvl - lo) / leg) - 0.5))
                )
                if sc > fb_score:
                    fb_score = sc
                    half_band = min(max(0.30 * atr14, 0.012 * lvl), 0.12 * leg)
                    lvl_r = round(float(lvl), 2)
                    best = {
                        "aoi_price": lvl_r,
                        "zone_low": round(max(lo, min(lvl_r, float(lvl) - half_band)), 2),
                        "zone_high": round(min(hi, max(lvl_r, float(lvl) + half_band)), 2),
                        "support_bounces": ns,
                        "resistance_bounces": nr,
                        "is_flip": is_flip,
                    }

    # Fallback 2: 50% equilibrium midpoint for fresh ATH/ATL legs with zero prior interior swings
    if best is None:
        eq = round(float(lo + 0.50 * leg), 2)
        half_band = min(max(0.25 * atr14, 0.010 * eq), 0.12 * leg)
        best = {
            "aoi_price": eq,
            "zone_low": round(max(lo, min(eq, eq - half_band)), 2),
            "zone_high": round(min(hi, max(eq, eq + half_band)), 2),
            "support_bounces": 0,
            "resistance_bounces": 0,
            "is_flip": False,
        }

    return best


def compute_buy_plan(
    analysis: TimeframeStructure,
    htf_analysis: Optional[TimeframeStructure] = None,
    score: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Compute a structural 'Where to Buy' Trade Plan anchored to the chart's proven
    Area of Interest (AOI / S&R Polarity Flip level) strictly between the recent
    `key_low` (HL/LL) and `key_high` (HH/LH), with Higher-Timeframe alignment checks.
    """
    spot = float(analysis.last_close or 0.0)
    kh = analysis.key_high
    kl = analysis.key_low
    tf = analysis.tf_code
    aoi = analysis.aoi
    htf_bearish = bool(
        htf_analysis is not None
        and htf_analysis.tf_code != tf
        and htf_analysis.structure == "BEARISH"
    )

    if spot <= 0 or kh is None or kl is None or kh.price <= kl.price:
        return {
            "tf": tf,
            "action": "WAIT_NO_DATA",
            "action_label": "INSUFFICIENT STRUCTURE DATA",
            "action_color": "slate",
            "buy_low": None,
            "buy_high": None,
            "aoi_price": None,
            "aoi_meta": None,
            "breakout_trigger": None,
            "stop_loss": None,
            "target_1": None,
            "target_2": None,
            "rr_ratio": None,
            "upside_pct": None,
            "risk_pct": None,
            "draw_box": False,
            "reason": f"Not enough confirmed swings on {tf} yet to map an Area of Interest (AOI).",
        }

    hi = float(kh.price)
    lo = float(kl.price)
    leg = max(hi - lo, spot * 0.03)
    pivots = analysis.pivots or []

    def _aoi_desc(info: Optional[Dict[str, Any]]) -> str:
        if not info:
            return ""
        tag = "S&R Flip" if info.get("is_flip") else "S/R"
        return (
            f"AOI KES {info['aoi_price']:.2f} "
            f"({info['support_bounces']}↑ sup / {info['resistance_bounces']}↓ res {tag})"
        )

    # --- CASE 1: BEARISH (DO NOT BUY INTO FALLING STRUCTURE!) ---
    if analysis.structure == "BEARISH":
        choch_trigger = round(hi, 2)
        support_watch = round(lo, 2)
        dist_to_choch = round(((choch_trigger - spot) / spot) * 100.0, 1)
        aoi_note = (
            f" Overhead {_aoi_desc(aoi)} between LL {lo:.2f} & LH {hi:.2f} acts as resistance where rallies reject."
            if aoi
            else ""
        )
        return {
            "tf": tf,
            "action": "WAIT_BEARISH",
            "action_label": "WAIT — BEARISH (DO NOT BUY YET)",
            "action_color": "red",
            "buy_low": None,
            "buy_high": None,
            "aoi_price": aoi["aoi_price"] if aoi else None,
            "aoi_meta": aoi,
            "breakout_trigger": choch_trigger,
            "stop_loss": round(lo * 0.985, 2),
            "target_1": None,
            "target_2": None,
            "rr_ratio": None,
            "upside_pct": None,
            "risk_pct": None,
            "draw_box": False,
            "reason": (
                f"{tf} structure is BEARISH ({analysis.state}).{aoi_note} "
                f"Wait for a Bullish CHoCH close above KES {choch_trigger:.2f} (+{dist_to_choch:.1f}%) "
                f"before buying, or watch KES {support_watch:.2f} (BOS Low) for a base."
            ),
        }

    # --- CASE 2: RANGING (BUY AT AOI OR RANGE LOW SUPPORT) ---
    if analysis.structure == "RANGING":
        if aoi:
            buy_low, buy_high = float(aoi["zone_low"]), float(aoi["zone_high"])
            basis_txt = f"{_aoi_desc(aoi)} inside range {lo:.2f}–{hi:.2f}"
        else:
            buy_low = round(lo, 2)
            buy_high = round(lo + 0.22 * leg, 2)
            basis_txt = f"Range Low support ({lo:.2f}–{hi:.2f})"
        entry_mid = (buy_low + buy_high) / 2.0
        stop_loss = round(lo * 0.98, 2)
        target_1 = round(hi, 2)
        target_2 = round(min(spot * 1.55, hi + 0.382 * leg), 2)
        risk = max(entry_mid - stop_loss, 0.01)
        reward = max(target_1 - entry_mid, 0.0)
        rr = round(reward / risk, 1)
        in_zone = buy_low * 0.985 <= spot <= buy_high * 1.02
        label = "BUY AT AOI SUPPORT (IN ZONE)" if in_zone else "WAIT FOR AOI / RANGE LOW"
        color = "amber" if htf_bearish else ("green" if in_zone else "blue")
        return {
            "tf": tf,
            "action": "BUY_RANGE_LOW",
            "action_label": label,
            "action_color": color,
            "buy_low": round(buy_low, 2),
            "buy_high": round(buy_high, 2),
            "aoi_price": aoi["aoi_price"] if aoi else None,
            "aoi_meta": aoi,
            "breakout_trigger": round(hi, 2),
            "stop_loss": stop_loss,
            "target_1": target_1,
            "target_2": target_2,
            "rr_ratio": rr,
            "upside_pct": round(((target_1 - entry_mid) / entry_mid) * 100.0, 1),
            "risk_pct": round(((entry_mid - stop_loss) / entry_mid) * 100.0, 1),
            "draw_box": not htf_bearish,
            "reason": (
                f"{tf} is RANGING. Best entry is around {basis_txt} "
                f"(KES {buy_low:.2f}–{buy_high:.2f}) with stop below KES {stop_loss:.2f}, "
                f"targeting Range High KES {hi:.2f} (~1:{rr:.1f} R:R)."
            ),
        }

    # --- CASE 3: BULLISH (`BULL_CORRECTION` or `BULL_IMPULSE`) ---
    # Anchor the Buy Zone directly to the proven AOI (S&R Polarity Flip) between key_low (HL) and key_high (HH)!
    post_lows = [p for p in pivots if p.kind == "LOW" and p.index > kh.index and p.price > lo]
    post_lhs = [p for p in pivots if p.kind == "HIGH" and p.index > kh.index and p.price < hi]
    breakout_trigger = round(post_lhs[-1].price, 2) if post_lhs else (round(hi, 2) if analysis.state == BULL_IMPULSE else None)

    if aoi is not None:
        buy_low = float(aoi["zone_low"])
        buy_high = float(aoi["zone_high"])
        aoi_note = f"{_aoi_desc(aoi)} between HL {lo:.2f} & HH {hi:.2f}"
    elif post_lows:
        recent_sup = min(p.price for p in post_lows[-2:])
        buy_low = round(max(lo * 1.005, recent_sup * 0.99), 2)
        buy_high = round(min(hi * 0.96, recent_sup * 1.035), 2)
        aoi_note = f"defended pullback support near KES {recent_sup:.2f}"
    else:
        buy_low = round(max(lo * 1.02, hi - 0.618 * leg), 2)
        buy_high = round(min(hi * 0.96, hi - 0.382 * leg), 2)
        aoi_note = f"pullback zone between HL {lo:.2f} & HH {hi:.2f}"

    stop_loss = round(lo * 0.985, 2)
    target_1 = (
        round(hi, 2)
        if analysis.state == BULL_CORRECTION
        else round(min(spot * 1.45, hi + 0.382 * leg), 2)
    )
    target_2 = round(min(spot * 1.65, hi + 0.618 * leg), 2)
    entry_mid = (buy_low + buy_high) / 2.0
    risk = max(entry_mid - stop_loss, 0.01)
    reward = max(target_1 - entry_mid, 0.0)
    rr = round(reward / risk, 1)
    upside_pct = round(((target_1 - entry_mid) / entry_mid) * 100.0, 1)
    risk_pct = round(((entry_mid - stop_loss) / entry_mid) * 100.0, 1)

    in_zone = buy_low * 0.985 <= spot <= buy_high * 1.025
    below_aoi = spot < buy_low * 0.985

    if htf_bearish:
        action = "WAIT_HTF_BEAR"
        action_label = "CAUTION — COUNTER-TREND vs WEEKLY BEARISH"
        action_color = "amber"
        reason = (
            f"{tf} has {aoi_note} (KES {buy_low:.2f}–{buy_high:.2f}), "
            f"BUT Weekly structure is BEARISH. Wait for Weekly to flip bullish "
            f"or keep size small with stop below KES {stop_loss:.2f}."
        )
    elif in_zone:
        action = "BUY_NOW"
        action_label = "BUY NOW — AT AOI SUPPORT"
        action_color = "green"
        brk_note = f" (or add on breakout close > KES {breakout_trigger:.2f})" if breakout_trigger else ""
        reason = (
            f"Price (KES {spot:.2f}) is right on {aoi_note} (KES {buy_low:.2f}–{buy_high:.2f}){brk_note}. "
            f"Stop below HL KES {stop_loss:.2f}; Target KES {target_1:.2f} ({upside_pct:+.1f}%, ~1:{rr:.1f} R:R)."
        )
    elif below_aoi:
        action = "BUY_PULLBACK"
        action_label = "BELOW AOI — WAIT FOR RECLAIM"
        action_color = "amber"
        reason = (
            f"Price (KES {spot:.2f}) slipped below {aoi_note} while still above protected HL KES {lo:.2f}. "
            f"Wait for a candle close back above KES {buy_high:.2f} so the AOI flips back to support "
            f"(stop below KES {stop_loss:.2f}, target KES {target_1:.2f})."
        )
    else:
        action = "BUY_PULLBACK"
        action_label = "WAIT FOR PULLBACK TO AOI"
        action_color = "blue"
        brk_note = f", or buy confirmed breakout > KES {breakout_trigger:.2f}" if breakout_trigger else ""
        reason = (
            f"Price (KES {spot:.2f}) is above {aoi_note}. Best R:R is waiting for a retest of "
            f"KES {buy_low:.2f}–{buy_high:.2f}{brk_note} (stop KES {stop_loss:.2f}, target KES {target_1:.2f}, ~1:{rr:.1f} R:R)."
        )

    return {
        "tf": tf,
        "action": action,
        "action_label": action_label,
        "action_color": action_color,
        "buy_low": round(buy_low, 2),
        "buy_high": round(buy_high, 2),
        "aoi_price": aoi["aoi_price"] if aoi else None,
        "aoi_meta": aoi,
        "breakout_trigger": breakout_trigger,
        "stop_loss": stop_loss,
        "target_1": target_1,
        "target_2": target_2,
        "rr_ratio": rr,
        "upside_pct": upside_pct,
        "risk_pct": risk_pct,
        "draw_box": not htf_bearish,
        "reason": reason,
    }


def run_top_down_analysis(loader: NSEDataLoader, symbol: str) -> Tuple[Dict[str, Any], Dict[str, TimeframeStructure]]:
    """Run the 5-timeframe (1W -> 1D -> 4H -> 2H -> 1H) strategy analysis for `symbol`."""
    analyses: Dict[str, TimeframeStructure] = {}
    for tf_label in TIMEFRAME_ORDER:
        tf_code = TF_LABEL_TO_CODE[tf_label]
        df, _ = loader.get_ohlcv(symbol, tf_code, force_refresh=False)
        analyses[tf_label] = analyze_timeframe_df(df, tf_code)

    interpreter = StructureInterpreter(analyses)
    return interpreter.build_report(symbol), analyses


def score_cached_top_down(
    loader: NSEDataLoader,
    symbol: str,
    threshold: float = 5.0,
) -> Tuple[float, str, int]:
    """
    Fast SQLite-only Top-Down strategy scorer for the NSE Screener.

    Evaluates all cached timeframes (1W, 1D, 4H, 2H, 1H) without touching the network.
    Returns `(score, signal, cached_tf_count)` where `signal` is strictly:
      - `BUY +X.X`  ONLY when `score > threshold` (strictly > 5.0)
      - `SELL -X.X` ONLY when `score < -threshold` (strictly < -5.0)
      - `--`        otherwise
    """
    analyses: Dict[str, TimeframeStructure] = {}
    cached_tfs = 0
    for tf_label in TIMEFRAME_ORDER:
        tf_code = TF_LABEL_TO_CODE[tf_label]
        df = loader.load_cached(symbol, tf_code)
        if not df.empty:
            cached_tfs += 1
        analyses[tf_label] = analyze_timeframe_df(df, tf_code)

    if cached_tfs == 0:
        return 0.0, "--", 0

    interpreter = StructureInterpreter(analyses)
    _, _, _, score = interpreter.overall_bias()

    if score > threshold:
        return score, f"BUY {score:+.1f}", cached_tfs
    if score < -threshold:
        return score, f"SELL {score:+.1f}", cached_tfs
    return score, "--", cached_tfs


# ----------------------------------------------------------------------
# Auto-Drawing Generator (Structure Legs, Key BOS/Invalidation Levels, Pullback TL)
# ----------------------------------------------------------------------
def generate_strategy_overlay(
    df: pd.DataFrame,
    tf_code: str,
    analysis: Optional[TimeframeStructure] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Generate chart drawings (TrendLines, HorizontalLines) and candle markers (HH/HL/LH/LL)
    according to the top-down market structure strategy.

    Every generated drawing includes `options["strategy"] = True` so it can be toggled
    cleanly without wiping out manual drawings (unless edited by the user).
    """
    if df is None or df.empty:
        return [], []

    if analysis is None:
        analysis = analyze_timeframe_df(df, tf_code)

    drawings: List[Dict[str, Any]] = []
    markers: List[Dict[str, Any]] = []

    pivots = analysis.pivots
    # Replicate exact Close-Line turns cleanly on the chart (last 24 turns on 1D/4H/2H/1H,
    # 20 on 1W) + live tail so segments hug the line chart rather than drawing one line across it.
    max_shown = 20 if tf_code == "1W" else 24
    recent_pivots = pivots[-max_shown:] if len(pivots) > max_shown else pivots

    # 1. Primary Swing Structure Legs (ZigZag TrendLines connecting confirmed HH/HL/LH/LL pivots)
    for i in range(len(recent_pivots) - 1):
        p1, p2 = recent_pivots[i], recent_pivots[i + 1]
        is_up = p2.price >= p1.price

        # Impulse vs pullback styling (sleek TradingView palette, subtle so manual drawings pop)
        if analysis.structure == "BULLISH":
            color = "rgba(8, 153, 129, 0.80)" if is_up else "rgba(245, 158, 11, 0.65)"
            style = 0 if is_up else 2  # Solid for impulse, Dashed for pullback
        elif analysis.structure == "BEARISH":
            color = "rgba(242, 54, 69, 0.80)" if not is_up else "rgba(245, 158, 11, 0.65)"
            style = 0 if not is_up else 2
        else:
            color = "rgba(120, 123, 134, 0.72)"
            style = 2

        drawings.append(
            {
                "type": "TrendLine",
                "points": [
                    {"time": p1.timestamp, "logical": p1.index, "price": round(p1.price, 4)},
                    {"time": p2.timestamp, "logical": p2.index, "price": round(p2.price, 4)},
                ],
                "options": {
                    "lineColor": color,
                    "width": 1.5 if style == 0 else 1,
                    "lineStyle": style,
                    "text": "",
                    "strategy": True,
                },
            }
        )

    # 1b. Developing Internal Tail Legs (from last primary pivot through confirmed internal sub-swings
    #     up to the live developing extremum so the overlay never stops dead before the live candle)
    tail_int = [p for p in (analysis.internal_pivots or []) if not recent_pivots or p.index > recent_pivots[-1].index]
    tail_chain: List[SwingPivot] = []
    if recent_pivots:
        tail_chain.append(recent_pivots[-1])
    tail_chain.extend(tail_int)
    if analysis.live_pivot is not None and (not tail_chain or analysis.live_pivot.index > tail_chain[-1].index):
        tail_chain.append(analysis.live_pivot)

    for i in range(len(tail_chain) - 1):
        p1, p2 = tail_chain[i], tail_chain[i + 1]
        is_up = p2.price >= p1.price
        is_live_seg = (analysis.live_pivot is not None and p2 is analysis.live_pivot)
        if analysis.structure == "BULLISH":
            color = "#5eead4" if is_up else "#fbbf24"
        elif analysis.structure == "BEARISH":
            color = "#fca5a5" if not is_up else "#fbbf24"
        else:
            color = "#94a3b8"
        drawings.append(
            {
                "type": "TrendLine",
                "points": [
                    {"time": p1.timestamp, "logical": p1.index, "price": round(p1.price, 4)},
                    {"time": p2.timestamp, "logical": p2.index, "price": round(p2.price, 4)},
                ],
                "options": {
                    "lineColor": color,
                    "width": 1 if is_live_seg else 2,
                    "lineStyle": 1 if is_live_seg else 2,  # Dotted for live leg, Dashed for confirmed internal
                    "text": "",
                    "strategy": True,
                },
            }
        )

    # 2. Pivot Candle Markers (HH, HL, LH, LL, EH, EL + internal tail iHH/iHL/iLH/iLL)
    for p in recent_pivots:
        if p.label in ("HH", "HL"):
            m_color = "#26a69a"
        elif p.label in ("LH", "LL"):
            m_color = "#ef5350"
        elif p.label in ("EH", "EL"):
            m_color = "#facc15"
        else:
            m_color = "#94a3b8"
        markers.append(
            {
                "time": pd.to_datetime(p.timestamp, unit="s"),
                "position": "above" if p.kind == "HIGH" else "below",
                "shape": "circle",
                "color": m_color,
                "text": f"{p.label} {p.price:.2f}",
            }
        )

    for p in tail_int:
        if p.label in ("HH", "HL"):
            m_color = "#5eead4"
        elif p.label in ("LH", "LL"):
            m_color = "#fca5a5"
        else:
            m_color = "#fcd34d"
        markers.append(
            {
                "time": pd.to_datetime(p.timestamp, unit="s"),
                "position": "above" if p.kind == "HIGH" else "below",
                "shape": "circle",
                "color": m_color,
                "text": f"i{p.label} {p.price:.2f}",
            }
        )

    # 3. Key Structure Horizontal Levels (Protected Invalidation + BOS Target / Range Bounds)
    key_h = analysis.key_high
    key_l = analysis.key_low

    if analysis.structure == "BULLISH":
        if key_h is not None:
            drawings.append(
                {
                    "type": "HorizontalLine",
                    "points": [{"time": None, "logical": key_h.index, "price": round(key_h.price, 4)}],
                    "options": {
                        "lineColor": "#38bdf8",
                        "width": 2,
                        "lineStyle": 2,  # Dashed
                        "text": f"{tf_code} BOS High ({key_h.price:.2f})",
                        "strategy": True,
                    },
                }
            )
        if key_l is not None:
            drawings.append(
                {
                    "type": "HorizontalLine",
                    "points": [{"time": None, "logical": key_l.index, "price": round(key_l.price, 4)}],
                    "options": {
                        "lineColor": "#26a69a",
                        "width": 3,
                        "lineStyle": 0,  # Solid
                        "text": f"{tf_code} HL Invalidation ({key_l.price:.2f})",
                        "strategy": True,
                    },
                }
            )
    elif analysis.structure == "BEARISH":
        if key_h is not None:
            drawings.append(
                {
                    "type": "HorizontalLine",
                    "points": [{"time": None, "logical": key_h.index, "price": round(key_h.price, 4)}],
                    "options": {
                        "lineColor": "#ef5350",
                        "width": 3,
                        "lineStyle": 0,
                        "text": f"{tf_code} LH Invalidation ({key_h.price:.2f})",
                        "strategy": True,
                    },
                }
            )
        if key_l is not None:
            drawings.append(
                {
                    "type": "HorizontalLine",
                    "points": [{"time": None, "logical": key_l.index, "price": round(key_l.price, 4)}],
                    "options": {
                        "lineColor": "#f97316",
                        "width": 2,
                        "lineStyle": 2,
                        "text": f"{tf_code} BOS Low ({key_l.price:.2f})",
                        "strategy": True,
                    },
                }
            )
    else:
        # Ranging market: plot Range High & Range Low
        if key_h is not None:
            drawings.append(
                {
                    "type": "HorizontalLine",
                    "points": [{"time": None, "logical": key_h.index, "price": round(key_h.price, 4)}],
                    "options": {
                        "lineColor": "#facc15",
                        "width": 2,
                        "lineStyle": 2,
                        "text": f"{tf_code} Range High ({key_h.price:.2f})",
                        "strategy": True,
                    },
                }
            )
        if key_l is not None:
            drawings.append(
                {
                    "type": "HorizontalLine",
                    "points": [{"time": None, "logical": key_l.index, "price": round(key_l.price, 4)}],
                    "options": {
                        "lineColor": "#facc15",
                        "width": 2,
                        "lineStyle": 2,
                        "text": f"{tf_code} Range Low ({key_l.price:.2f})",
                        "strategy": True,
                    },
                }
            )

    # 4. Pullback Break Trendline (when in BULL_CORRECTION or BEAR_CORRECTION)
    # Tracks descending Lower Highs during a bullish pullback (or ascending Higher Lows during a bearish bounce)
    if analysis.state == BULL_CORRECTION and key_h is not None:
        sub_after_high = df.iloc[key_h.index :]
        if len(sub_after_high) >= 6:
            pb_swings = detect_swings(
                df,
                left=2,
                right=2,
                lookback=max(20, len(df) - key_h.index + 5),
                tf_code=tf_code,
            )
            pb_highs = [p for p in pb_swings if p.kind == "HIGH" and p.index >= key_h.index]
            if len(pb_highs) >= 2 and pb_highs[-1].price < pb_highs[0].price:
                a, b = pb_highs[0], pb_highs[-1]
                drawings.append(
                    {
                        "type": "TrendLine",
                        "points": [
                            {"time": a.timestamp, "logical": a.index, "price": round(a.price, 4)},
                            {"time": b.timestamp, "logical": b.index, "price": round(b.price, 4)},
                        ],
                        "options": {
                            "lineColor": "#fbbf24",
                            "width": 3,
                            "lineStyle": 2,
                            "text": f"{tf_code} Pullback Break TL",
                            "strategy": True,
                        },
                    }
                )
    elif analysis.state == BEAR_CORRECTION and key_l is not None:
        sub_after_low = df.iloc[key_l.index :]
        if len(sub_after_low) >= 6:
            pb_swings = detect_swings(
                df,
                left=2,
                right=2,
                lookback=max(20, len(df) - key_l.index + 5),
                tf_code=tf_code,
            )
            pb_lows = [p for p in pb_swings if p.kind == "LOW" and p.index >= key_l.index]
            if len(pb_lows) >= 2 and pb_lows[-1].price > pb_lows[0].price:
                a, b = pb_lows[0], pb_lows[-1]
                drawings.append(
                    {
                        "type": "TrendLine",
                        "points": [
                            {"time": a.timestamp, "logical": a.index, "price": round(a.price, 4)},
                            {"time": b.timestamp, "logical": b.index, "price": round(b.price, 4)},
                        ],
                        "options": {
                            "lineColor": "#fbbf24",
                            "width": 3,
                            "lineStyle": 2,
                            "text": f"{tf_code} Bounce Break TL",
                            "strategy": True,
                        },
                    }
                )

    # 5. Area of Interest (AOI — S&R Polarity Flip Line) + AOI Buy Zone Box
    plan = compute_buy_plan(analysis)
    aoi = analysis.aoi
    n_bars = len(df)
    if aoi is not None:
        aoi_p = float(aoi["aoi_price"])
        flip_lbl = (
            f"{aoi['support_bounces']}↑/{aoi['resistance_bounces']}↓ Flip"
            if aoi.get("is_flip")
            else f"{aoi['support_bounces']}↑/{aoi['resistance_bounces']}↓ S/R"
        )
        is_bear = analysis.structure == "BEARISH"
        aoi_col = "#f59e0b" if is_bear else "#10b981"
        aoi_role = "AOI Resist" if is_bear else "AOI Buy Line"
        drawings.append(
            {
                "type": "HorizontalLine",
                "points": [{"time": None, "logical": max(0, n_bars - 1), "price": round(aoi_p, 4)}],
                "options": {
                    "lineColor": aoi_col,
                    "width": 2,
                    "lineStyle": 3,  # Large Dashed so it stands out cleanly from solid Invalidation & dashed BOS
                    "text": f"{tf_code} {aoi_role} {aoi_p:.2f} ({flip_lbl})",
                    "strategy": True,
                },
            }
        )

    if plan.get("draw_box") and plan.get("buy_low") is not None and plan.get("buy_high") is not None:
        span_bars = min(max(14, n_bars // 12), 45)
        idx_start = max(0, n_bars - span_bars)
        idx_end = n_bars - 1
        times_ns = pd.to_datetime(df["time"]).astype("datetime64[ns]").astype("int64") // 10**9
        t_start = int(times_ns.iloc[idx_start])
        t_end = int(times_ns.iloc[idx_end])
        b_lo = float(plan["buy_low"])
        b_hi = float(plan["buy_high"])
        sl = plan.get("stop_loss")
        tp1 = plan.get("target_1")
        rr = plan.get("rr_ratio")
        rr_txt = f" | 1:{rr:.1f}" if rr else ""
        sl_txt = f" SL {sl:.2f}" if sl else ""
        tp_txt = f" TP {tp1:.2f}" if tp1 else ""
        box_label = f"{tf_code} AOI BUY {b_lo:.2f}-{b_hi:.2f} ({sl_txt.strip()} |{tp_txt}{rr_txt})"
        drawings.append(
            {
                "type": "Box",
                "points": [
                    {"time": t_start, "logical": idx_start, "price": round(b_hi, 4)},
                    {"time": t_end, "logical": idx_end, "price": round(b_lo, 4)},
                ],
                "options": {
                    "lineColor": "#10b981",
                    "fillColor": "rgba(16, 185, 129, 0.20)",
                    "width": 2,
                    "lineStyle": 0,
                    "text": box_label,
                    "strategy": True,
                },
            }
        )

    return drawings, markers
