"""
NSE Pro Desktop Charting Application (lightweight-charts-python + tvDatafeed + SQLite).

Upgraded Features:
- Deep SQLite OHLCV cache (~2,000-2,500+ bars per timeframe) for NSEKE stocks (`nse_data.db`)
- 5-Timeframe Top-Down Support: 1W, 1D, 4H, 2H, 1H (matching user's trading.py strategy)
- TradingView-style Drawing Editor: right-click or double-click any drawing to edit
  Name/Label (rendered live on chart), Color, Thickness (1-5px), Line Style, or Delete
- Unlimited persistent drawings auto-saved per ticker in `drawings.json`
- Built-in Top-Down Nested-Fractal Market Structure Strategy (`strategy.py`):
  - Auto-draws HH/HL/LH/LL swing legs, BOS/Invalidation horizontal levels, and Pullback Break trendlines
  - Interactive 5-timeframe Top-Down Interpretation Panel (`1W -> 1D -> 4H -> 2H -> 1H`)
- Synchronized 4-Pane Layout: Main Chart + Paired MTF Chart + RSI/MACD/ATR + Clickable NSE Screener
- Historical Bar Replay mode + CSV Export + Price-Level Alert badges
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd
from lightweight_charts import Chart

from data_loader import (
    CORE_TICKERS,
    DEFAULT_FETCH_BARS,
    MTF_PAIR,
    NSE_WATCHLIST,
    TIMEFRAMES,
    NSEDataLoader,
)
from drawing_store import DrawingStore
from indicators import compute_all_indicators, scan_cached_nse, series_df
from strategy import (
    analyze_timeframe_df,
    generate_strategy_overlay,
    run_top_down_analysis,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("nse_app")

# TradingView-inspired dark theme colors
BG_COLOR = "#0d1117"
PANEL_BG = "#131722"
GRID_COLOR = "rgba(42, 46, 57, 0.45)"
TEXT_COLOR = "#d1d4dc"
BORDER_COLOR = "#2a2e39"
UP_COLOR = "#26a69a"
DOWN_COLOR = "#ef5350"
VOL_UP = "rgba(38, 166, 154, 0.45)"
VOL_DOWN = "rgba(239, 83, 80, 0.45)"

DEFAULT_TICKER = "SCOM"
DEFAULT_TIMEFRAME = "1D"
REPLAY_LOOKBACK_BARS = 60

# Floating Top-Down Strategy Report Modal (injected once into the WebView DOM)
# Leading semicolon prevents ASI concatenation bugs when appended to other scripts.
_STRATEGY_MODAL_JS = r"""
;(function() {
    if (window.__nseStrategyModal) return;

    const backdrop = document.createElement('div');
    backdrop.style.cssText = (
        'position:fixed;inset:0;background:rgba(0,0,0,0.58);z-index:25000;' +
        'display:none;align-items:center;justify-content:center;'
    );

    const panel = document.createElement('div');
    panel.style.cssText = (
        'width:760px;max-width:92vw;max-height:86vh;overflow-y:auto;' +
        'background:#111622;border:1px solid #334155;border-radius:10px;' +
        'box-shadow:0 20px 50px rgba(0,0,0,0.75);padding:18px 20px;color:#e2e8f0;' +
        'font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;font-size:13px;'
    );
    backdrop.appendChild(panel);
    document.body.appendChild(backdrop);

    backdrop.addEventListener('mousedown', (ev) => {
        if (ev.target === backdrop) backdrop.style.display = 'none';
    });
    document.addEventListener('keydown', (ev) => {
        if (ev.key === 'Escape' && backdrop.style.display === 'flex') {
            backdrop.style.display = 'none';
        }
    });

    function esc(s) {
        return String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
    }

    function stateColor(st) {
        if (st === 'BULL_IMPULSE') return '#26a69a';
        if (st === 'BULL_CORRECTION') return '#38bdf8';
        if (st === 'BEAR_IMPULSE') return '#ef5350';
        if (st === 'BEAR_CORRECTION') return '#f59e0b';
        return '#94a3b8';
    }

    function biasBg(b) {
        if (b === 'BUY') return 'rgba(38,166,154,0.22);border:1px solid #26a69a;color:#5eead4';
        if (b === 'SELL') return 'rgba(239,83,80,0.22);border:1px solid #ef5350;color:#fca5a5';
        return 'rgba(148,163,184,0.18);border:1px solid #64748b;color:#cbd5e1';
    }

    window.__nseStrategyModal = {
        show: function(report) {
            const rowsHtml = (report.rows || []).map(r => `
                <tr style="border-bottom:1px solid #1e293b;">
                    <td style="padding:7px 8px;font-weight:700;">${esc(r.tf)} <span style="color:#64748b;font-weight:400;">(${esc(r.code)})</span></td>
                    <td style="padding:7px 8px;font-weight:600;color:${r.structure==='BULLISH'?'#26a69a':r.structure==='BEARISH'?'#ef5350':'#94a3b8'};">${esc(r.structure)}</td>
                    <td style="padding:7px 8px;color:${r.pullback==='YES'?'#fbbf24':'#94a3b8'};">${esc(r.pullback)}</td>
                    <td style="padding:7px 8px;font-weight:600;color:${stateColor(r.state)};">${esc(r.state_label)}</td>
                    <td style="padding:7px 8px;text-align:right;color:#64748b;">${esc(r.bars)}</td>
                </tr>
            `).join('');

            const pairsHtml = (report.pairs || []).map(p => `
                <div style="background:#0d1117;border:1px solid #1e293b;border-left:3px solid #2962ff;border-radius:6px;padding:10px 12px;margin-bottom:8px;">
                    <div style="font-weight:700;color:#93c5fd;margin-bottom:4px;">${esc(p.pair)}</div>
                    <div style="line-height:1.48;color:#cbd5e1;">${esc(p.text)}</div>
                </div>
            `).join('');

            panel.innerHTML = `
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;border-bottom:1px solid #1e293b;padding-bottom:10px;">
                    <div>
                        <div style="font-size:16px;font-weight:700;color:#f8fafc;">
                            Top-Down Market Structure — NSEKE:${esc(report.symbol)}
                        </div>
                        <div style="font-size:11px;color:#94a3b8;margin-top:2px;">
                            Nested-Fractal Price Action (1W → 1D → 4H → 2H → 1H)
                        </div>
                    </div>
                    <div style="display:flex;align-items:center;gap:10px;">
                        <span style="padding:4px 10px;border-radius:6px;font-weight:700;background:${biasBg(report.bias)};">
                            ${esc(report.bias)} (${esc(report.confidence)})
                        </span>
                        <button id="nse-strat-close" style="background:#1e293b;border:none;color:#e2e8f0;padding:5px 10px;border-radius:5px;cursor:pointer;font-weight:600;">Close</button>
                    </div>
                </div>

                <div style="background:#0d1117;border:1px solid #1e293b;border-radius:6px;padding:9px 12px;margin-bottom:12px;color:#f1f5f9;">
                    <strong>Overall Read:</strong> ${esc(report.headline)}
                </div>

                <table style="width:100%;border-collapse:collapse;margin-bottom:14px;font-size:12px;">
                    <thead>
                        <tr style="border-bottom:1px solid #334155;color:#94a3b8;text-align:left;">
                            <th style="padding:6px 8px;">Timeframe</th>
                            <th style="padding:6px 8px;">Structure</th>
                            <th style="padding:6px 8px;">Pullback</th>
                            <th style="padding:6px 8px;">State</th>
                            <th style="padding:6px 8px;text-align:right;">Bars</th>
                        </tr>
                    </thead>
                    <tbody>${rowsHtml}</tbody>
                </table>

                <div style="font-weight:700;color:#f8fafc;margin-bottom:8px;">Nested Timeframe Interpretations</div>
                ${pairsHtml}
            `;

            const closeBtn = document.getElementById('nse-strat-close');
            if (closeBtn) closeBtn.onclick = () => { backdrop.style.display = 'none'; };
            backdrop.style.display = 'flex';
        },
        hide: function() {
            backdrop.style.display = 'none';
        }
    };
})();
"""


class NSEChartApp:
    """Orchestrates the multi-timeframe desktop charting window, data cache, strategy & drawings."""

    def __init__(self, initial_symbol: str = DEFAULT_TICKER) -> None:
        self.loader = NSEDataLoader()
        self.drawings = DrawingStore()

        self.symbol: str = (initial_symbol or DEFAULT_TICKER).strip().upper()
        self.timeframe: str = DEFAULT_TIMEFRAME
        self.mtf_timeframe: str = MTF_PAIR[DEFAULT_TIMEFRAME]
        self._suppress_mtf_cb: bool = False
        self.osc_mode: str = "RSI"

        self.show_ema: bool = True
        self.show_bb: bool = False
        self.auto_strategy_lines: bool = True
        self.chart_mode: str = "candles"  # "candles" or "line" (close-line internal structure view)
        self.live_enabled: bool = False
        self.live_interval_sec: int = 60
        self._scanning_active: bool = False

        # Replay state
        self.replay_active: bool = False
        self.replay_index: int = 0
        self.full_df: pd.DataFrame = pd.DataFrame()
        self.enriched_df: pd.DataFrame = pd.DataFrame()
        self.mtf_df: pd.DataFrame = pd.DataFrame()
        self.last_source: str = "cache"
        self._current_strategy_drawings: List[Dict[str, Any]] = []
        self._current_mtf_strategy_drawings: List[Dict[str, Any]] = []
        self._current_strategy_state: str = ""

        # Active indicator & line-chart series references
        self._overlay_lines: Dict[str, object] = {}
        self._osc_series: List[object] = []
        self._close_line_main: Optional[object] = None
        self._close_line_mtf: Optional[object] = None

        # Track known tickers (expands dynamically when user searches a custom NSE ticker)
        self.tickers: List[str] = list(NSE_WATCHLIST)

        self._build_ui()

    # ------------------------------------------------------------------
    # Safe lightweight-charts 2.1 JS helpers (work around library bugs!)
    # ------------------------------------------------------------------
    @staticmethod
    def _set_spinner(target: Chart, visible: bool) -> None:
        state = "block" if visible else "none"
        target.run_script(f"if ({target.id}.spinner) {target.id}.spinner.style.display = '{state}';")

    @staticmethod
    def _click_switcher_option(widget: Any, option: str) -> None:
        """
        Safely activate a SwitcherWidget option by clicking its actual DOM `<button>`.
        This avoids lightweight-charts 2.1's buggy `SwitcherWidget.set(str)` (which
        passes a string instead of a DOM element) while keeping the switcher's internal
        active-button state 100% synchronized.
        """
        opt_json = json.dumps(option)
        widget.run_script(
            f"""
            ;(function() {{
                const w = {widget.id};
                if (!w || !w.intervalElements) return;
                const target = {opt_json};
                const btn = w.intervalElements.find((b) => b.innerText === target);
                if (btn) btn.click();
            }})();
            """
        )

    @staticmethod
    def _set_menu_ui(widget: Any, option: str) -> None:
        """Update a MenuWidget's displayed label cleanly without re-firing callbacks."""
        widget.value = option
        opt_json = json.dumps(f"{option} ↓")
        widget.run_script(
            f"""
            if ({widget.id} && {widget.id}.widget && {widget.id}.widget.elem) {{
                {widget.id}.widget.elem.innerText = {opt_json};
            }}
            """
        )

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        # 1. Main Chart (left-top, 72% x 73%) with full interactive drawing toolbox
        self.chart = Chart(
            width=1480,
            height=890,
            title="NSE Pro Charting Terminal (NSEKE)",
            inner_width=0.72,
            inner_height=0.73,
            position="left",
            toolbox=True,
        )
        self.chart.win.style(
            background_color=BG_COLOR,
            hover_background_color="#232936",
            click_background_color="#30384a",
            active_background_color="#2962ff",
            muted_background_color="rgba(41, 98, 255, 0.25)",
            border_color=BORDER_COLOR,
            color=TEXT_COLOR,
            active_color="#ffffff",
        )
        self._style_chart(self.chart, show_volume=True)

        # Main Topbar controls (compact TradingView-style layout)
        self.chart.topbar.menu(
            "symbol",
            tuple(self.tickers),
            default=self.symbol,
            separator=True,
            align="left",
            func=self._on_symbol_change,
        )
        self.chart.topbar.switcher(
            "timeframe",
            tuple(TIMEFRAMES.keys()),
            default=self.timeframe,
            align="left",
            func=self._on_timeframe_change,
        )
        self.chart.topbar.button(
            "chart_type_btn",
            "Line",
            separator=True,
            align="left",
            toggle=False,
            func=self._on_toggle_chart_type,
        )
        self.chart.topbar.button(
            "auto_lines_btn",
            "Auto: ON",
            separator=True,
            align="left",
            toggle=False,
            func=self._on_toggle_auto_lines,
        )
        self.chart.topbar.button(
            "strategy_btn",
            "Strategy",
            separator=False,
            align="left",
            toggle=False,
            func=self._on_open_strategy_panel,
        )
        self.chart.topbar.button(
            "hide_btn",
            "Hide",
            separator=True,
            align="left",
            toggle=False,
            func=self._on_toggle_hide_drawings,
        )
        self.chart.topbar.button(
            "ema_btn",
            "EMA",
            separator=True,
            align="left",
            toggle=False,
            func=self._on_toggle_ema,
        )
        self.chart.topbar.button(
            "bb_btn",
            "BB",
            separator=False,
            align="left",
            toggle=False,
            func=self._on_toggle_bb,
        )
        self.chart.topbar.button(
            "replay_btn",
            "Replay",
            separator=True,
            align="left",
            toggle=False,
            func=self._on_toggle_replay,
        )
        self.chart.topbar.button(
            "step_btn",
            ">",
            separator=False,
            align="left",
            toggle=False,
            func=self._on_replay_step,
        )
        self.chart.topbar.button(
            "reset_btn",
            "Reset",
            separator=True,
            align="left",
            toggle=False,
            func=self._on_reset_chart,
        )
        self.chart.topbar.button(
            "live_btn",
            "Live: OFF",
            separator=False,
            align="left",
            toggle=False,
            func=self._on_toggle_live,
        )
        self.chart.topbar.button(
            "refresh_btn",
            "Refresh",
            separator=False,
            align="left",
            toggle=False,
            func=self._on_refresh,
        )
        self.chart.topbar.button(
            "clear_btn",
            "Clear",
            separator=False,
            align="left",
            toggle=False,
            func=self._on_clear_drawings,
        )
        self.chart.topbar.textbox(
            "status",
            initial_text="Loading NSEKE:SCOM...",
            align="right",
        )

        # 2. Secondary MTF Chart (right-top, 28% x 52%) synced crosshairs + toolbox
        self.mtf_chart = self.chart.create_subchart(
            position="right",
            width=0.28,
            height=0.52,
            sync=True,
            sync_crosshairs_only=True,
            toolbox=True,
        )
        self._style_chart(self.mtf_chart, show_volume=True)
        # Explicitly create spinner on MTF chart so spinner calls never throw undefined errors!
        self.mtf_chart.run_script(f"Lib.Handler.makeSpinner({self.mtf_chart.id});")
        self.mtf_chart.topbar.textbox("mtf_label", initial_text="Higher TF Context", align="left")
        self.mtf_chart.topbar.switcher(
            "mtf_tf",
            tuple(TIMEFRAMES.keys()),
            default=self.mtf_timeframe,
            align="right",
            func=self._on_mtf_timeframe_change,
        )

        # 3. NSE Watchlist & Screener Table (right-bottom, 28% x 48%)
        self.table = self.chart.create_table(
            width=0.28,
            height=0.48,
            headings=("Ticker", "KES", "1D%", "RSI", "Signal"),
            widths=(0.20, 0.20, 0.19, 0.14, 0.27),
            alignments=("left", "right", "right", "right", "center"),
            position="right",
            background_color=PANEL_BG,
            border_color=BORDER_COLOR,
            border_width=1,
            func=self._on_table_row_click,
        )
        self.table.header(1)
        self.table.header[0] = "NSE Screener (BUY/SELL if |score| > 5.0)"
        self.table.footer(2, func=self._on_table_footer_click)
        self.table.footer[0] = "Scan 5-TF Signals"
        self.table.footer[1] = "Export CSV"

        # 4. Synchronized Oscillator Sub-Pane (left-bottom, 72% x 27%)
        self.osc_chart = self.chart.create_subchart(
            position="left",
            width=0.72,
            height=0.27,
            sync=True,
            toolbox=False,
        )
        self._style_chart(self.osc_chart, show_volume=False)
        self.osc_chart.hide_data()
        self.osc_chart.topbar.switcher(
            "osc_mode",
            ("RSI", "MACD", "ATR"),
            default=self.osc_mode,
            align="left",
            func=self._on_osc_mode_change,
        )
        self.osc_chart.topbar.textbox("osc_info", initial_text="RSI (14)", align="right")

        # Install persistent drawing store + TradingView-style Settings Editor (Color/Width/Name)
        self.drawings.bind_chart(
            self.chart,
            get_tag=lambda: self.symbol,
            on_change=self._on_drawings_saved,
        )
        self.drawings.bind_chart(
            self.mtf_chart,
            get_tag=lambda: f"{self.symbol}__MTF",
        )

        # Install floating Top-Down Strategy Modal
        self.chart.run_script(_STRATEGY_MODAL_JS, run_last=True)

        # Search-anywhere event (type any NSE ticker on the keyboard + Enter)
        self.chart.events.search += self._on_search

        # Keyboard shortcuts
        self.chart.hotkey("alt", ("1", "2", "3", "4", "5"), self._on_timeframe_hotkey)
        self.chart.hotkey("alt", "r", lambda _key: self._on_refresh(self.chart))
        self.chart.hotkey("alt", "n", lambda _key: self._on_replay_step(self.chart))
        self.chart.hotkey("alt", "s", lambda _key: self._on_open_strategy_panel(self.chart))
        self.chart.hotkey("alt", "0", lambda _key: self._on_reset_chart(self.chart))
        self.chart.hotkey("alt", "h", lambda _key: self._on_toggle_hide_drawings(self.chart))
        self.chart.hotkey("alt", "l", lambda _key: self._on_toggle_chart_type(self.chart))

    @staticmethod
    def _style_chart(target: Chart, show_volume: bool = True) -> None:
        target.layout(
            background_color=PANEL_BG,
            text_color=TEXT_COLOR,
            font_size=12,
        )
        target.grid(vert_enabled=True, horz_enabled=True, color=GRID_COLOR)
        target.candle_style(
            up_color=UP_COLOR,
            down_color=DOWN_COLOR,
            border_up_color=UP_COLOR,
            border_down_color=DOWN_COLOR,
            wick_up_color=UP_COLOR,
            wick_down_color=DOWN_COLOR,
        )
        target.crosshair(
            mode="normal",
            vert_color="#758696",
            horz_color="#758696",
            vert_label_background_color="#2a2e39",
            horz_label_background_color="#2a2e39",
        )
        target.precision(2)
        target.legend(
            visible=True,
            ohlc=show_volume,
            percent=show_volume,
            lines=True,
            color=TEXT_COLOR,
            font_size=11,
            color_based_on_candle=True,
        )
        if show_volume:
            target.volume_config(
                scale_margin_top=0.82,
                scale_margin_bottom=0.0,
                up_color=VOL_UP,
                down_color=VOL_DOWN,
            )

    # ------------------------------------------------------------------
    # Data loading & rendering
    # ------------------------------------------------------------------
    def _load_main_chart(self, force_refresh: bool = False) -> None:
        self._set_spinner(self.chart, True)
        try:
            df, source = self.loader.get_ohlcv(
                self.symbol,
                self.timeframe,
                n_bars=DEFAULT_FETCH_BARS,
                force_refresh=force_refresh,
            )
            self.last_source = source
            self.full_df = df

            if df.empty:
                self.enriched_df = pd.DataFrame()
                self._current_strategy_drawings = []
                self._apply_chart_mode(self.chart, pd.DataFrame(), is_main=True)
                self.chart.set(pd.DataFrame())
                self.chart.clear_markers()
                self._clear_overlays()
                self._clear_oscillator()
                self.chart.watermark(
                    f"No data for NSEKE:{self.symbol} ({self.timeframe})", font_size=24
                )
                self._update_status_text(custom=f"NSEKE:{self.symbol} ({self.timeframe}) — no TradingView data")
                return

            self.replay_active = False
            self.chart.topbar["replay_btn"].set("Replay")
            self.enriched_df = compute_all_indicators(df)
            self._render_active_df(self.enriched_df)
        except Exception as exc:
            logger.exception("Error loading main chart for %s (%s): %s", self.symbol, self.timeframe, exc)
            self._update_status_text(custom=f"Error loading {self.symbol}: {exc}")
        finally:
            self._set_spinner(self.chart, False)

    def _render_active_df(self, df: pd.DataFrame) -> None:
        if df is None or df.empty:
            return

        ohlcv_cols = ["time", "open", "high", "low", "close", "volume"]
        self.chart.set(df[ohlcv_cols])
        self.chart.clear_markers()

        # Analyze market structure on active timeframe
        tf_analysis = analyze_timeframe_df(df, self.timeframe)
        self._current_strategy_state = tf_analysis.state

        if self.auto_strategy_lines:
            strat_drawings, strat_markers = generate_strategy_overlay(df, self.timeframe, tf_analysis)
            self._current_strategy_drawings = strat_drawings
            if strat_markers and not self.drawings.hidden:
                self.chart.marker_list(strat_markers)
        else:
            self._current_strategy_drawings = []

        self.chart.watermark(
            f"NSEKE : {self.symbol}  •  {self.timeframe}",
            font_size=34,
            color="rgba(180, 188, 208, 0.14)",
        )
        self.chart.legend(
            visible=True,
            ohlc=True,
            percent=True,
            lines=True,
            text=f"NSEKE:{self.symbol} ({self.timeframe}) [{tf_analysis.state}]",
            color=TEXT_COLOR,
            font_size=11,
            color_based_on_candle=True,
        )

        # Render Candles vs Line chart mode (internal movement view)
        self._apply_chart_mode(self.chart, df, is_main=True)

        # Render indicator overlays & synced oscillator sub-pane
        self._render_overlays(df)
        self._render_oscillator(df)

        # Reload manual persisted drawings + optional strategy auto-lines
        self.drawings.apply_to_chart(
            self.chart,
            self.symbol,
            extra_drawings=self._current_strategy_drawings if self.auto_strategy_lines else None,
        )
        self._update_status_text()

    def _load_mtf_chart(self, force_refresh: bool = False) -> None:
        self._set_spinner(self.mtf_chart, True)
        try:
            df, _ = self.loader.get_ohlcv(
                self.symbol,
                self.mtf_timeframe,
                n_bars=DEFAULT_FETCH_BARS,
                force_refresh=force_refresh,
            )
            self.mtf_df = df
            if df.empty:
                self.mtf_chart.set(pd.DataFrame())
                self.mtf_chart.clear_markers()
                self._current_mtf_strategy_drawings = []
                self.mtf_chart.watermark(
                    f"{self.symbol} {self.mtf_timeframe} (No data)", font_size=18
                )
                return

            self.mtf_chart.set(df[["time", "open", "high", "low", "close", "volume"]])
            self.mtf_chart.clear_markers()

            mtf_analysis = analyze_timeframe_df(df, self.mtf_timeframe)
            mtf_extra = None
            if self.auto_strategy_lines:
                mtf_extra, mtf_markers = generate_strategy_overlay(df, self.mtf_timeframe, mtf_analysis)
                self._current_mtf_strategy_drawings = mtf_extra
                if mtf_markers and not self.drawings.hidden:
                    self.mtf_chart.marker_list(mtf_markers)
            else:
                self._current_mtf_strategy_drawings = []

            self._apply_chart_mode(self.mtf_chart, df, is_main=False)

            self.mtf_chart.topbar["mtf_label"].set(
                f"MTF: {self.symbol} ({self.mtf_timeframe})"
            )
            self.mtf_chart.watermark(
                f"{self.symbol} • {self.mtf_timeframe}",
                font_size=24,
                color="rgba(180, 188, 208, 0.14)",
            )
            self.mtf_chart.legend(
                visible=True,
                ohlc=True,
                percent=True,
                lines=False,
                text=f"{self.symbol} ({self.mtf_timeframe}) [{mtf_analysis.state}]",
                color=TEXT_COLOR,
                font_size=10,
                color_based_on_candle=True,
            )
            self.drawings.apply_to_chart(
                self.mtf_chart,
                f"{self.symbol}__MTF",
                extra_drawings=mtf_extra,
            )
        except Exception as exc:
            logger.exception("Error loading MTF chart for %s (%s): %s", self.symbol, self.mtf_timeframe, exc)
        finally:
            self._set_spinner(self.mtf_chart, False)

    def _apply_chart_mode(self, target: Chart, df: pd.DataFrame, is_main: bool) -> None:
        """Toggle between Candlesticks and clean Close-Line chart for viewing internal movements."""
        existing = self._close_line_main if is_main else self._close_line_mtf
        if existing is not None:
            self._safe_delete_series(target, existing)
            if is_main:
                self._close_line_main = None
            else:
                self._close_line_mtf = None

        if self.chart_mode == "line" and df is not None and not df.empty:
            # Hide candlestick bars while keeping volume visible & rendering crisp close line
            target.run_script(f";{target.id}.series.applyOptions({{visible: false}});")
            close_df = df[["time", "close"]].rename(columns={"close": "Close"}).dropna()
            line = target.create_line(
                name="Close",
                color="#38bdf8",
                width=2,
                price_line=True,
                price_label=True,
            )
            line.set(close_df)
            if is_main:
                self._close_line_main = line
            else:
                self._close_line_mtf = line
        else:
            target.run_script(f";{target.id}.series.applyOptions({{visible: true}});")

    # ------------------------------------------------------------------
    # Overlays & oscillator rendering
    # ------------------------------------------------------------------
    @staticmethod
    def _safe_delete_series(chart: Chart, series_obj: Any) -> None:
        """
        Safely remove a Line or Histogram series and its legend row.

        Works around a bug in lightweight-charts 2.1 where `Line.delete()` and
        `Histogram.delete()` call `legend.div.removeChild(row)` even though `row`
        is mounted under `legend.seriesContainer`, throwing a DOM NotFoundError
        that crashes the PyWebView event loop on every ticker/timeframe switch!
        """
        if series_obj in chart._lines:
            chart._lines.remove(series_obj)
        chart.run_script(
            f"""
            ;(function() {{
                try {{
                    if (typeof {series_obj.id} === 'undefined' || !{series_obj.id}) return;
                    const item = {chart.id}.legend._lines.find((l) => l.series === {series_obj.id}.series);
                    {chart.id}.legend._lines = {chart.id}.legend._lines.filter((l) => l !== item);
                    if (item && item.row && item.row.parentNode) {{
                        item.row.parentNode.removeChild(item.row);
                    }}
                    {chart.id}.chart.removeSeries({series_obj.id}.series);
                    delete {series_obj.id};
                }} catch (e) {{}}
            }})();
            """
        )

    def _clear_overlays(self) -> None:
        for line in list(self._overlay_lines.values()):
            self._safe_delete_series(self.chart, line)
        self._overlay_lines.clear()

    def _render_overlays(self, df: pd.DataFrame) -> None:
        self._clear_overlays()
        if df.empty:
            return

        if self.show_ema:
            ema_specs = [
                ("EMA 20", "#f59e0b", 1),
                ("EMA 50", "#38bdf8", 2),
                ("EMA 200", "#a855f7", 2),
            ]
            for name, color, width in ema_specs:
                sub = series_df(df, name)
                if not sub.empty:
                    line = self.chart.create_line(
                        name=name,
                        color=color,
                        width=width,
                        price_line=False,
                        price_label=True,
                    )
                    line.set(sub)
                    self._overlay_lines[name] = line

        if self.show_bb:
            bb_specs = [
                ("BB Upper", "rgba(100, 181, 246, 0.65)", "solid"),
                ("BB Mid", "rgba(148, 163, 184, 0.55)", "dashed"),
                ("BB Lower", "rgba(100, 181, 246, 0.65)", "solid"),
            ]
            for name, color, style in bb_specs:
                sub = series_df(df, name)
                if not sub.empty:
                    line = self.chart.create_line(
                        name=name,
                        color=color,
                        style=style,
                        width=1,
                        price_line=False,
                        price_label=False,
                    )
                    line.set(sub)
                    self._overlay_lines[name] = line

    def _clear_oscillator(self) -> None:
        for item in list(self._osc_series):
            self._safe_delete_series(self.osc_chart, item)
        self._osc_series.clear()

    def _render_oscillator(self, df: pd.DataFrame) -> None:
        self._clear_oscillator()
        if df.empty:
            return

        if self.osc_mode == "RSI":
            sub = series_df(df, "RSI 14")
            if not sub.empty:
                rsi_line = self.osc_chart.create_line(
                    name="RSI 14",
                    color="#c084fc",
                    width=2,
                    price_line=False,
                    price_label=True,
                )
                rsi_line.set(sub)
                ob = pd.DataFrame({"time": sub["time"], "OB 70": 70.0})
                os_df = pd.DataFrame({"time": sub["time"], "OS 30": 30.0})
                ob_line = self.osc_chart.create_line(
                    name="OB 70",
                    color="rgba(239, 83, 80, 0.45)",
                    style="dashed",
                    width=1,
                    price_line=False,
                    price_label=False,
                )
                ob_line.set(ob)
                os_line = self.osc_chart.create_line(
                    name="OS 30",
                    color="rgba(38, 166, 154, 0.45)",
                    style="dashed",
                    width=1,
                    price_line=False,
                    price_label=False,
                )
                os_line.set(os_df)
                self._osc_series.extend([rsi_line, ob_line, os_line])
                latest = sub["RSI 14"].iloc[-1]
                self.osc_chart.topbar["osc_info"].set(f"RSI(14): {latest:.1f}")

        elif self.osc_mode == "MACD":
            macd_df = series_df(df, "MACD")
            sig_df = series_df(df, "Signal")
            hist_df = series_df(df, "Hist")
            if not hist_df.empty:
                hist = self.osc_chart.create_histogram(
                    name="Hist",
                    color="rgba(38, 166, 154, 0.55)",
                    price_line=False,
                    price_label=False,
                )
                hist.set(hist_df)
                self._osc_series.append(hist)
            if not macd_df.empty:
                m_line = self.osc_chart.create_line(
                    name="MACD",
                    color="#38bdf8",
                    width=2,
                    price_line=False,
                    price_label=True,
                )
                m_line.set(macd_df)
                self._osc_series.append(m_line)
            if not sig_df.empty:
                s_line = self.osc_chart.create_line(
                    name="Signal",
                    color="#f97316",
                    width=1,
                    price_line=False,
                    price_label=True,
                )
                s_line.set(sig_df)
                self._osc_series.append(s_line)
            if not macd_df.empty:
                self.osc_chart.topbar["osc_info"].set(
                    f"MACD(12,26,9): {macd_df['MACD'].iloc[-1]:.2f}"
                )

        elif self.osc_mode == "ATR":
            sub = series_df(df, "ATR 14")
            if not sub.empty:
                atr_line = self.osc_chart.create_line(
                    name="ATR 14",
                    color="#facc15",
                    width=2,
                    price_line=False,
                    price_label=True,
                )
                atr_line.set(sub)
                self._osc_series.append(atr_line)
                self.osc_chart.topbar["osc_info"].set(
                    f"ATR(14): KES {sub['ATR 14'].iloc[-1]:.2f}"
                )

    # ------------------------------------------------------------------
    # Screener / Watchlist table
    # ------------------------------------------------------------------
    def _populate_screener(self) -> None:
        self.table.clear()

        cached = self.loader.list_cached_symbols("1D")
        ordered: List[str] = []
        for s in self.tickers + cached:
            if s not in ordered:
                ordered.append(s)

        scanned = {
            r.symbol: r
            for r in scan_cached_nse(
                self.loader, symbols=ordered, timeframe="1D", signal_threshold=5.0
            )
        }

        # Sort so active BUY/SELL signals (|score| > 5.0) appear first, then other cached tickers, then uncached
        def _sort_key(sym: str):
            r = scanned.get(sym)
            if r is None:
                return (2, 0.0, ordered.index(sym))
            has_sig = 0 if r.signal != "--" else 1
            return (has_sig, -abs(r.strategy_score), ordered.index(sym))

        display_order = sorted(ordered, key=_sort_key)

        for sym in display_order:
            row_data = scanned.get(sym)
            if row_data is None:
                row = self.table.new_row(sym, "--", "--", "--", "CLICK")
                row._style("color", "Signal", "#64748b")
                continue

            chg_str = f"{row_data.chg_1d_pct:+.2f}%"
            rsi_str = f"{row_data.rsi_14:.0f}" if row_data.rsi_14 is not None else "--"
            row = self.table.new_row(
                row_data.symbol,
                f"{row_data.close:.2f}",
                chg_str,
                rsi_str,
                row_data.signal,
            )

            if sym == self.symbol:
                row.background_color("Ticker", "rgba(41, 98, 255, 0.35)")

            if row_data.chg_1d_pct > 0:
                row._style("color", "1D%", UP_COLOR)
            elif row_data.chg_1d_pct < 0:
                row._style("color", "1D%", DOWN_COLOR)

            if row_data.rsi_14 is not None:
                if row_data.rsi_14 >= 70:
                    row._style("color", "RSI", DOWN_COLOR)
                elif row_data.rsi_14 <= 30:
                    row._style("color", "RSI", UP_COLOR)

            if row_data.signal.startswith("BUY"):
                row._style("color", "Signal", UP_COLOR)
                row.background_color("Signal", "rgba(38, 166, 154, 0.18)")
            elif row_data.signal.startswith("SELL"):
                row._style("color", "Signal", DOWN_COLOR)
                row.background_color("Signal", "rgba(239, 83, 80, 0.18)")
            else:
                row._style("color", "Signal", "#64748b")

    # ------------------------------------------------------------------
    # Status bar & alerts
    # ------------------------------------------------------------------
    def _update_status_text(self, custom: Optional[str] = None) -> None:
        if custom:
            self.chart.topbar["status"].set(custom)
            return

        active_df = (
            self.enriched_df.iloc[: self.replay_index]
            if self.replay_active and self.replay_index > 0
            else self.enriched_df
        )
        n_drawings = self.drawings.count(self.symbol)

        if active_df.empty:
            self.chart.topbar["status"].set(f"{self.symbol} | Drawings: {n_drawings}")
            return

        last_close = float(active_df["close"].iloc[-1])
        if len(active_df) >= 2:
            prev_close = float(active_df["close"].iloc[-2])
            chg = (last_close - prev_close) / prev_close * 100.0 if prev_close else 0.0
            price_part = f"KES {last_close:.2f} ({chg:+.2f}%)"
        else:
            price_part = f"KES {last_close:.2f}"

        alerts = self.drawings.check_horizontal_alerts(self.symbol, active_df)
        alert_part = f" | ALERT: {', '.join(alerts[:2])}" if alerts else ""

        if self.replay_active:
            mode_part = f"Replay {self.replay_index}/{len(self.enriched_df)}"
        else:
            mode_part = f"{len(active_df)} bars ({self.last_source})"

        self.chart.topbar["status"].set(
            f"{price_part} | {mode_part} | Drawings: {n_drawings}{alert_part}"
        )

    # ------------------------------------------------------------------
    # Event handlers
    # ------------------------------------------------------------------
    def _switch_symbol(self, new_symbol: str) -> None:
        sym = new_symbol.strip().upper()
        if not sym:
            return
        if ":" in sym:
            sym = sym.split(":", 1)[1].strip()

        self.symbol = sym
        if sym not in self.tickers:
            self.tickers.insert(0, sym)
            self.chart.topbar["symbol"].update_items(*self.tickers)

        self._set_menu_ui(self.chart.topbar["symbol"], sym)
        self._load_main_chart(force_refresh=False)
        if not self.full_df.empty:
            self._load_mtf_chart(force_refresh=False)
        else:
            self.mtf_df = pd.DataFrame()
            self.mtf_chart.set(pd.DataFrame())
            self.mtf_chart.clear_markers()
            self.mtf_chart.watermark(f"{sym} (No TradingView data)", font_size=18)
        self._populate_screener()

    def _on_symbol_change(self, chart: Chart) -> None:
        self._switch_symbol(chart.topbar["symbol"].value)

    def _on_search(self, _chart: Chart, searched_string: str) -> None:
        self._switch_symbol(searched_string)

    def _on_timeframe_change(self, chart: Chart) -> None:
        tf = chart.topbar["timeframe"].value
        if tf not in TIMEFRAMES:
            return
        self.timeframe = tf
        self._load_main_chart(force_refresh=False)

        target_mtf = MTF_PAIR.get(tf, "1W")
        if target_mtf != self.mtf_timeframe:
            self.mtf_timeframe = target_mtf
            self._suppress_mtf_cb = True
            self._click_switcher_option(self.mtf_chart.topbar["mtf_tf"], target_mtf)
        self._load_mtf_chart(force_refresh=False)

    def _on_timeframe_hotkey(self, key: str) -> None:
        mapping = {"1": "1W", "2": "1D", "3": "4H", "4": "2H", "5": "1H"}
        tf = mapping.get(str(key))
        if tf and tf != self.timeframe:
            self._click_switcher_option(self.chart.topbar["timeframe"], tf)

    def _on_mtf_timeframe_change(self, chart: Chart) -> None:
        if self._suppress_mtf_cb:
            self._suppress_mtf_cb = False
            return
        self.mtf_timeframe = chart.topbar["mtf_tf"].value
        self._load_mtf_chart(force_refresh=False)

    def _on_osc_mode_change(self, chart: Chart) -> None:
        self.osc_mode = chart.topbar["osc_mode"].value
        active = (
            self.enriched_df.iloc[: self.replay_index]
            if self.replay_active and self.replay_index > 0
            else self.enriched_df
        )
        self._render_oscillator(active)

    def _on_toggle_chart_type(self, chart: Chart) -> None:
        self.chart_mode = "line" if self.chart_mode == "candles" else "candles"
        chart.topbar["chart_type_btn"].set("Candles" if self.chart_mode == "line" else "Line")
        active = (
            self.enriched_df.iloc[: self.replay_index]
            if self.replay_active and self.replay_index > 0
            else self.enriched_df
        )
        self._apply_chart_mode(self.chart, active, is_main=True)
        self._apply_chart_mode(self.mtf_chart, self.mtf_df, is_main=False)

    def _on_toggle_hide_drawings(self, chart: Chart) -> None:
        self.drawings.hidden = not self.drawings.hidden
        chart.topbar["hide_btn"].set("Show" if self.drawings.hidden else "Hide")
        if self.drawings.hidden:
            self.chart.clear_markers()
            self.mtf_chart.clear_markers()
            self.drawings.apply_to_chart(self.chart, self.symbol)
            self.drawings.apply_to_chart(self.mtf_chart, f"{self.symbol}__MTF")
        else:
            active = (
                self.enriched_df.iloc[: self.replay_index]
                if self.replay_active and self.replay_index > 0
                else self.enriched_df
            )
            self._render_active_df(active)
            self._load_mtf_chart(force_refresh=False)
        self._update_status_text()

    def _on_reset_chart(self, _chart: Chart) -> None:
        """Reset zoom, time scale, and price auto-scale across all chart panes (TradingView Reset)."""
        for target in (self.chart, self.mtf_chart, self.osc_chart):
            target.run_script(
                f"""
                ;(function() {{
                    try {{
                        {target.id}.chart.priceScale('right').applyOptions({{ autoScale: true }});
                        {target.id}.chart.timeScale().resetTimeScale();
                        {target.id}.chart.timeScale().scrollToRealTime();
                        if ({target.id}.__nseRenderLabels) {{
                            setTimeout({target.id}.__nseRenderLabels, 80);
                        }}
                    }} catch (e) {{}}
                }})();
                """
            )
        self._update_status_text(custom=f"Chart view reset — NSEKE:{self.symbol} ({self.timeframe})")

    def _on_toggle_auto_lines(self, chart: Chart) -> None:
        self.auto_strategy_lines = not self.auto_strategy_lines
        chart.topbar["auto_lines_btn"].set(
            f"Auto: {'ON' if self.auto_strategy_lines else 'OFF'}"
        )
        active = (
            self.enriched_df.iloc[: self.replay_index]
            if self.replay_active and self.replay_index > 0
            else self.enriched_df
        )
        self._render_active_df(active)
        self._load_mtf_chart(force_refresh=False)

    def _on_open_strategy_panel(self, _chart: Chart) -> None:
        self._update_status_text(custom=f"Analyzing 5-TF top-down structure for {self.symbol}...")
        self._set_spinner(self.chart, True)
        try:
            report, _ = run_top_down_analysis(self.loader, self.symbol)
            payload = json.dumps(report)
            self.chart.run_script(
                f";if (window.__nseStrategyModal) window.__nseStrategyModal.show({payload});"
            )
            # Refresh screener too since 5-TF data for this symbol is now freshly cached!
            self._populate_screener()
        except Exception as exc:
            logger.exception("Strategy analysis failed for %s: %s", self.symbol, exc)
            self._update_status_text(custom=f"Strategy error: {exc}")
            return
        finally:
            self._set_spinner(self.chart, False)
        self._update_status_text()

    def _on_toggle_ema(self, chart: Chart) -> None:
        self.show_ema = not self.show_ema
        chart.topbar["ema_btn"].set("EMA" if self.show_ema else "EMA:OFF")
        active = (
            self.enriched_df.iloc[: self.replay_index]
            if self.replay_active and self.replay_index > 0
            else self.enriched_df
        )
        self._render_overlays(active)

    def _on_toggle_bb(self, chart: Chart) -> None:
        self.show_bb = not self.show_bb
        chart.topbar["bb_btn"].set("BB:ON" if self.show_bb else "BB")
        active = (
            self.enriched_df.iloc[: self.replay_index]
            if self.replay_active and self.replay_index > 0
            else self.enriched_df
        )
        self._render_overlays(active)

    def _on_toggle_replay(self, chart: Chart) -> None:
        if self.enriched_df.empty or len(self.enriched_df) <= 15:
            return
        if not self.replay_active:
            self.replay_active = True
            self.replay_index = max(10, len(self.enriched_df) - REPLAY_LOOKBACK_BARS)
            chart.topbar["replay_btn"].set("Exit Replay")
            self._render_active_df(self.enriched_df.iloc[: self.replay_index])
        else:
            self.replay_active = False
            chart.topbar["replay_btn"].set("Replay")
            self._render_active_df(self.enriched_df)

    def _on_replay_step(self, _chart: Chart) -> None:
        if not self.replay_active or self.enriched_df.empty:
            return
        if self.replay_index < len(self.enriched_df):
            self.replay_index += 1
            self._render_active_df(self.enriched_df.iloc[: self.replay_index])
        else:
            self.replay_active = False
            self.chart.topbar["replay_btn"].set("Replay")
            self._update_status_text()

    def _on_refresh(self, _chart: Chart) -> None:
        self._update_status_text(custom=f"Refreshing NSEKE:{self.symbol} (~2500 bars)...")
        self._load_main_chart(force_refresh=True)
        self._load_mtf_chart(force_refresh=True)
        self._populate_screener()

    def _on_clear_drawings(self, _chart: Chart) -> None:
        self.drawings.clear_chart(
            self.chart,
            self.symbol,
            keep_extra=self._current_strategy_drawings if self.auto_strategy_lines else None,
        )
        self._update_status_text()

    def _on_drawings_saved(self, tag: str, _count: int) -> None:
        if tag == self.symbol:
            self._update_status_text()

    def _on_table_row_click(self, row: dict) -> None:
        sym = row.get("Ticker")
        if sym:
            self._switch_symbol(sym)

    def _on_toggle_live(self, chart: Chart) -> None:
        self.live_enabled = not self.live_enabled
        chart.topbar["live_btn"].set("Live: ON" if self.live_enabled else "Live: OFF")
        if self.live_enabled:
            self._update_status_text(
                custom=f"Live auto-refresh ON (60s poll) — NSEKE:{self.symbol}"
            )
        else:
            self._update_status_text()

    async def _live_poll_loop(self) -> None:
        """Background non-blocking live poll loop (updates active ticker every 60s when Live: ON)."""
        while self.chart.is_alive:
            await asyncio.sleep(self.live_interval_sec)
            if not self.live_enabled or self.replay_active or self._scanning_active:
                continue
            try:
                sym, tf = self.symbol, self.timeframe
                df = await asyncio.to_thread(self.loader.refresh, sym, tf, 60, True)
                if df is not None and not df.empty and sym == self.symbol and tf == self.timeframe:
                    self.full_df = df
                    self.last_source = f"live {datetime.now().strftime('%H:%M')}"
                    self.enriched_df = compute_all_indicators(df)
                    self._render_active_df(self.enriched_df)
                    self._populate_screener()
            except Exception as exc:
                logger.warning("Live poll failed for %s (%s): %s", self.symbol, self.timeframe, exc)

    def _on_table_footer_click(self, _table, box_id: int) -> None:
        if box_id == 0:
            if self._scanning_active:
                self._update_status_text(custom="Scan already running in background...")
                return
            asyncio.create_task(self._scan_watchlist_async())
        elif box_id == 1:
            if not self.enriched_df.empty:
                out_path = self.loader.export_csv(
                    self.symbol, self.timeframe, extra_df=self.enriched_df
                )
                self._update_status_text(custom=f"Exported {out_path.name} -> exports/")

    async def _scan_watchlist_async(self) -> None:
        """Non-blocking background 5-TF screener scan so the desktop window never freezes."""
        self._scanning_active = True
        scan_list = self.tickers[:15]
        self._set_spinner(self.chart, True)
        try:
            for idx, sym in enumerate(scan_list, start=1):
                if not self.chart.is_alive:
                    return
                self._update_status_text(
                    custom=f"Scanning ({idx}/{len(scan_list)}): {sym}..."
                )
                for tf in TIMEFRAMES:
                    if self.loader.get_sync_info(sym, tf) is None:
                        await asyncio.to_thread(
                            self.loader.get_ohlcv, sym, tf, DEFAULT_FETCH_BARS, False
                        )
                        await asyncio.sleep(0.15)
                self._populate_screener()
        except Exception as exc:
            logger.warning("Background scan error: %s", exc)
        finally:
            self._scanning_active = False
            self._set_spinner(self.chart, False)
            self._update_status_text()

    # ------------------------------------------------------------------
    # Launch
    # ------------------------------------------------------------------
    async def _run_async(self) -> None:
        poll_task = asyncio.create_task(self._live_poll_loop())
        try:
            await self.chart.show_async()
        finally:
            poll_task.cancel()

    def run(self) -> None:
        self._load_main_chart(force_refresh=False)
        self._load_mtf_chart(force_refresh=False)
        self._populate_screener()
        asyncio.run(self._run_async())


def main() -> None:
    initial_ticker = DEFAULT_TICKER
    if len(sys.argv) >= 2:
        arg = sys.argv[1].strip()
        if arg in ("--ticker", "-t") and len(sys.argv) >= 3:
            initial_ticker = sys.argv[2].strip().upper()
        elif not arg.startswith("-"):
            initial_ticker = arg.upper()
    app = NSEChartApp(initial_symbol=initial_ticker)
    app.run()


if __name__ == "__main__":
    main()
