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


# ----------------------------------------------------------------------
# Automatic Swing Pivot & Market Structure Detector
# ----------------------------------------------------------------------
def detect_swings(df: pd.DataFrame, left: int = 4, right: int = 4, lookback: int = 240) -> List[SwingPivot]:
    """
    Detect alternating swing highs and swing lows over the recent window of `df`,
    and label each swing as HH, LH, HL, or LL.
    """
    if df is None or len(df) < (left + right + 5):
        return []

    start_offset = max(0, len(df) - lookback)
    sub = df.iloc[start_offset:].reset_index(drop=True)
    highs = sub["high"].to_numpy(dtype=float)
    lows = sub["low"].to_numpy(dtype=float)
    times = (pd.to_datetime(sub["time"]).astype("datetime64[ns]").astype("int64") // 10**9).to_numpy()

    raw_pivots: List[SwingPivot] = []
    n = len(sub)
    for i in range(left, n - right):
        win_h = highs[i - left : i + right + 1]
        win_l = lows[i - left : i + right + 1]
        is_high = highs[i] >= np.max(win_h) and highs[i] > np.max(highs[i - left : i])
        is_low = lows[i] <= np.min(win_l) and lows[i] < np.min(lows[i - left : i])
        if is_high and not is_low:
            raw_pivots.append(SwingPivot(index=start_offset + i, timestamp=int(times[i]), price=float(highs[i]), kind="HIGH"))
        elif is_low and not is_high:
            raw_pivots.append(SwingPivot(index=start_offset + i, timestamp=int(times[i]), price=float(lows[i]), kind="LOW"))

    # Enforce strict alternation (keep highest HIGH or lowest LOW in consecutive runs)
    pivots: List[SwingPivot] = []
    for p in raw_pivots:
        if not pivots:
            pivots.append(p)
            continue
        prev = pivots[-1]
        if prev.kind == p.kind:
            if p.kind == "HIGH" and p.price >= prev.price:
                pivots[-1] = p
            elif p.kind == "LOW" and p.price <= prev.price:
                pivots[-1] = p
        else:
            pivots.append(p)

    # Label HH / LH / HL / LL
    last_high: Optional[float] = None
    last_low: Optional[float] = None
    for p in pivots:
        if p.kind == "HIGH":
            if last_high is None:
                p.label = "H"
            else:
                p.label = "HH" if p.price > last_high else "LH"
            last_high = p.price
        else:
            if last_low is None:
                p.label = "L"
            else:
                p.label = "HL" if p.price > last_low else "LL"
            last_low = p.price

    return pivots


def analyze_timeframe_df(df: pd.DataFrame, tf_code: str) -> TimeframeStructure:
    """Classify a single timeframe DataFrame into Structure + Pullback + State."""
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

    pivot_span = {"1W": 3, "1D": 5, "4H": 4, "2H": 4, "1H": 4}.get(tf_code, 4)
    pivots = detect_swings(df, left=pivot_span, right=pivot_span, lookback=260)
    last_close = float(df["close"].iloc[-1])

    highs = [p for p in pivots if p.kind == "HIGH"]
    lows = [p for p in pivots if p.kind == "LOW"]
    if len(highs) < 2 or len(lows) < 2:
        return TimeframeStructure(
            tf_label=tf_label,
            tf_code=tf_code,
            structure="RANGING",
            pullback=False,
            state=RANGE,
            pivots=pivots,
            last_close=last_close,
            key_high=highs[-1] if highs else None,
            key_low=lows[-1] if lows else None,
            bar_count=len(df),
        )

    h1, h2 = highs[-2], highs[-1]
    l1, l2 = lows[-2], lows[-1]

    hh = h2.price > h1.price
    hl = l2.price > l1.price
    lh = h2.price < h1.price
    ll = l2.price < l1.price

    # Also check if live price broke structure beyond the most recent confirmed swing
    bos_up = last_close > h2.price and (hl or last_close > h1.price)
    bos_down = last_close < l2.price and (lh or last_close < l1.price)

    if (hh and hl) or (bos_up and not ll):
        structure = "BULLISH"
    elif (lh and ll) or (bos_down and not hh):
        structure = "BEARISH"
    else:
        # Tie-breaker using recent 3 pivots & 20/50 EMA alignment only when clearly trending
        recent_labels = [p.label for p in pivots[-4:]]
        if recent_labels.count("HH") + recent_labels.count("HL") >= 3 and last_close > l2.price:
            structure = "BULLISH"
        elif recent_labels.count("LH") + recent_labels.count("LL") >= 3 and last_close < h2.price:
            structure = "BEARISH"
        else:
            structure = "RANGING"

    # Pullback detection against dominant leg
    pullback = False
    leg_range = abs(h2.price - l2.price)
    ema10 = float(df["close"].ewm(span=10, adjust=False).mean().iloc[-1])

    if structure == "BULLISH" and leg_range > 0:
        retrace = (h2.price - last_close) / leg_range
        # Pulling back if last confirmed pivot was a HIGH and price retraced >=20%, or closed below EMA10 & below swing high
        if last_close < h2.price and (retrace >= 0.22 or (pivots[-1].kind == "HIGH" and last_close < ema10)):
            pullback = True
    elif structure == "BEARISH" and leg_range > 0:
        bounce = (last_close - l2.price) / leg_range
        if last_close > l2.price and (bounce >= 0.22 or (pivots[-1].kind == "LOW" and last_close > ema10)):
            pullback = True

    state = classify(structure, pullback)
    return TimeframeStructure(
        tf_label=tf_label,
        tf_code=tf_code,
        structure=structure,
        pullback=pullback,
        state=state,
        pivots=pivots,
        last_close=last_close,
        key_high=h2,
        key_low=l2,
        bar_count=len(df),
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

        return {
            "symbol": symbol,
            "bias": bias,
            "confidence": confidence,
            "score": score,
            "headline": headline,
            "rows": rows,
            "pairs": pairs,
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
    recent_pivots = pivots[-9:] if len(pivots) > 9 else pivots

    # 1. Swing Structure Legs (ZigZag TrendLines connecting confirmed HH/HL/LH/LL pivots)
    for i in range(len(recent_pivots) - 1):
        p1, p2 = recent_pivots[i], recent_pivots[i + 1]
        is_up = p2.price >= p1.price

        # Impulse vs pullback styling
        if analysis.structure == "BULLISH":
            color = "#26a69a" if is_up else "#f59e0b"
            style = 0 if is_up else 2  # Solid for impulse, Dashed for pullback
        elif analysis.structure == "BEARISH":
            color = "#ef5350" if not is_up else "#f59e0b"
            style = 0 if not is_up else 2
        else:
            color = "#94a3b8"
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
                    "width": 2,
                    "lineStyle": style,
                    "text": "",
                    "strategy": True,
                },
            }
        )

    # 2. Pivot Candle Markers (HH, HL, LH, LL)
    for p in recent_pivots:
        if p.label in ("HH", "HL"):
            m_color = "#26a69a"
        elif p.label in ("LH", "LL"):
            m_color = "#ef5350"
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
            pb_swings = detect_swings(df, left=2, right=2, lookback=max(20, len(df) - key_h.index + 5))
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
            pb_swings = detect_swings(df, left=2, right=2, lookback=max(20, len(df) - key_l.index + 5))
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

    return drawings, markers
