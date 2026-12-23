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
import multiprocessing as mp
import re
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
from indicators import ScreenerRow, compute_all_indicators, scan_cached_nse, series_df
from safe_webview import install_safe_webview, setup_crash_logging, show_error_dialog
from backtester import backtest_watchlist, run_backtest
from strategy import (
    analyze_timeframe_df,
    compute_buy_plan,
    generate_strategy_overlay,
    run_top_down_analysis,
)

logger = logging.getLogger("nse_app")

# TradingView Supercharts dark theme palette
BG_COLOR = "#131722"
PANEL_BG = "#131722"
CHROME_BG = "#1e222d"
GRID_COLOR = "rgba(42, 46, 57, 0.30)"
TEXT_COLOR = "#d1d4dc"
BORDER_COLOR = "#2a2e39"
UP_COLOR = "#089981"
DOWN_COLOR = "#f23645"
VOL_UP = "rgba(8, 153, 129, 0.36)"
VOL_DOWN = "rgba(242, 54, 69, 0.36)"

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

    function planAccent(col) {
        if (col === 'green') return { border: '#10b981', bg: 'rgba(16,185,129,0.16)', fg: '#6ee7b7' };
        if (col === 'blue') return { border: '#38bdf8', bg: 'rgba(56,189,248,0.16)', fg: '#7dd3fc' };
        if (col === 'amber') return { border: '#f59e0b', bg: 'rgba(245,158,11,0.16)', fg: '#fcd34d' };
        if (col === 'red') return { border: '#ef5350', bg: 'rgba(239,83,80,0.16)', fg: '#fca5a5' };
        return { border: '#64748b', bg: 'rgba(100,116,139,0.16)', fg: '#cbd5e1' };
    }

    function fmtKes(v) {
        return (v != null && !isNaN(v)) ? ('KES ' + Number(v).toFixed(2)) : '--';
    }

    window.__nseStrategyModal = {
        show: function(report) {
            const tp = report.trade_plan || {};
            const acc = planAccent(tp.action_color);
            const hasZone = tp.buy_low != null && tp.buy_high != null;
            const buyZoneTxt = hasZone
                ? `KES ${Number(tp.buy_low).toFixed(2)} – ${Number(tp.buy_high).toFixed(2)}`
                : (tp.breakout_trigger != null ? `Only on close > KES ${Number(tp.breakout_trigger).toFixed(2)}` : '--');
            const brkTxt = (hasZone && tp.breakout_trigger != null)
                ? `<div style="font-size:11px;color:#94a3b8;margin-top:2px;">Breakout trigger: &gt; KES ${Number(tp.breakout_trigger).toFixed(2)}</div>`
                : '';
            const slTxt = tp.stop_loss != null
                ? `${fmtKes(tp.stop_loss)}${tp.risk_pct != null ? ' (-' + Number(tp.risk_pct).toFixed(1) + '%)' : ''}`
                : '--';
            const tp1Txt = tp.target_1 != null
                ? `${fmtKes(tp.target_1)}${tp.upside_pct != null ? ' (+' + Number(tp.upside_pct).toFixed(1) + '%)' : ''}`
                : '--';
            const rrTxt = tp.rr_ratio != null ? `1 : ${Number(tp.rr_ratio).toFixed(1)}` : '--';

            const tradePlanHtml = tp.action_label ? `
                <div style="background:#0b1220;border:1px solid ${acc.border};border-left:4px solid ${acc.border};border-radius:8px;padding:12px 14px;margin-bottom:14px;">
                    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:10px;">
                        <div style="font-weight:700;color:#f8fafc;font-size:13px;">
                            Where to Buy — Structural Trade Plan (${esc(tp.tf || '1D')})
                        </div>
                        <span style="padding:3px 9px;border-radius:5px;font-size:11px;font-weight:700;background:${acc.bg};border:1px solid ${acc.border};color:${acc.fg};">
                            ${esc(tp.action_label)}
                        </span>
                    </div>
                    <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-bottom:9px;">
                        <div style="background:#0d1117;border:1px solid #1e293b;border-radius:6px;padding:7px 9px;">
                            <div style="font-size:10px;color:#94a3b8;text-transform:uppercase;">Buy Zone</div>
                            <div style="font-weight:700;color:${hasZone ? '#34d399' : '#fca5a5'};margin-top:2px;">${buyZoneTxt}</div>
                            ${brkTxt}
                        </div>
                        <div style="background:#0d1117;border:1px solid #1e293b;border-radius:6px;padding:7px 9px;">
                            <div style="font-size:10px;color:#94a3b8;text-transform:uppercase;">Stop-Loss (HL)</div>
                            <div style="font-weight:700;color:#f87171;margin-top:2px;">${slTxt}</div>
                        </div>
                        <div style="background:#0d1117;border:1px solid #1e293b;border-radius:6px;padding:7px 9px;">
                            <div style="font-size:10px;color:#94a3b8;text-transform:uppercase;">Target 1 (BOS)</div>
                            <div style="font-weight:700;color:#38bdf8;margin-top:2px;">${tp1Txt}</div>
                            ${tp.target_2 != null ? `<div style="font-size:11px;color:#94a3b8;margin-top:2px;">TP2: ${fmtKes(tp.target_2)}</div>` : ''}
                        </div>
                        <div style="background:#0d1117;border:1px solid #1e293b;border-radius:6px;padding:7px 9px;">
                            <div style="font-size:10px;color:#94a3b8;text-transform:uppercase;">Risk : Reward</div>
                            <div style="font-weight:700;color:#fbbf24;margin-top:2px;">${rrTxt}</div>
                        </div>
                    </div>
                    <div style="font-size:12px;line-height:1.45;color:#cbd5e1;">${esc(tp.reason || '')}</div>
                </div>
            ` : '';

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

                ${tradePlanHtml}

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

# Floating Historical Strategy Backtester Modal (single-ticker + 12-ticker NSE benchmark)
_BACKTEST_MODAL_JS = r"""
;(function() {
    if (window.__nseBacktestModal) return;

    const backdrop = document.createElement('div');
    backdrop.style.cssText = (
        'position:fixed;inset:0;background:rgba(0,0,0,0.62);z-index:25500;' +
        'display:none;align-items:center;justify-content:center;'
    );

    const panel = document.createElement('div');
    panel.style.cssText = (
        'width:860px;max-width:94vw;max-height:88vh;overflow-y:auto;' +
        'background:#111622;border:1px solid #334155;border-radius:10px;' +
        'box-shadow:0 20px 55px rgba(0,0,0,0.8);padding:18px 20px;color:#e2e8f0;' +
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

    function pctColor(v) {
        return Number(v) >= 0 ? '#26a69a' : '#ef5350';
    }

    function fmtPct(v) {
        const n = Number(v || 0);
        return (n >= 0 ? '+' : '') + n.toFixed(2) + '%';
    }

    function emitAction(arg) {
        if (typeof window.callbackFunction === 'function') {
            window.callbackFunction('nse_backtest_action_~_' + arg);
        }
    }

    function renderEquitySvg(curve) {
        if (!curve || curve.length < 2) {
            return '<div style="color:#94a3b8;padding:18px;text-align:center;">Not enough points to plot equity curve.</div>';
        }
        const W = 790, H = 155, padL = 56, padR = 16, padT = 14, padB = 22;
        const vals = [];
        curve.forEach(pt => { vals.push(Number(pt.strategy), Number(pt.buy_hold)); });
        let minV = Math.min(...vals), maxV = Math.max(...vals);
        if (maxV - minV < 1) { maxV += 1; minV -= 1; }
        const spanV = maxV - minV;
        const n = curve.length;
        const sx = i => padL + (i / (n - 1)) * (W - padL - padR);
        const sy = v => padT + (1 - (v - minV) / spanV) * (H - padT - padB);

        const stratPts = curve.map((pt, i) => `${sx(i).toFixed(1)},${sy(pt.strategy).toFixed(1)}`).join(' ');
        const bhPts = curve.map((pt, i) => `${sx(i).toFixed(1)},${sy(pt.buy_hold).toFixed(1)}`).join(' ');
        const baseY = sy(100000).toFixed(1);
        const lastStrat = curve[n - 1].strategy;
        const stratColor = lastStrat >= 100000 ? '#26a69a' : '#f59e0b';

        return `
            <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:155px;display:block;background:#0d1117;border:1px solid #1e293b;border-radius:6px;">
                <line x1="${padL}" y1="${baseY}" x2="${W - padR}" y2="${baseY}" stroke="#334155" stroke-dasharray="3,3" stroke-width="1" />
                <polyline fill="none" stroke="#64748b" stroke-width="1.5" stroke-dasharray="4,3" points="${bhPts}" />
                <polyline fill="none" stroke="${stratColor}" stroke-width="2.4" points="${stratPts}" />
                <text x="6" y="${padT + 8}" fill="#94a3b8" font-size="10">${Math.round(maxV).toLocaleString()}</text>
                <text x="6" y="${H - padB}" fill="#94a3b8" font-size="10">${Math.round(minV).toLocaleString()}</text>
                <text x="${padL}" y="${H - 6}" fill="#64748b" font-size="10">${esc(curve[0].date)}</text>
                <text x="${W - padR - 64}" y="${H - 6}" fill="#64748b" font-size="10">${esc(curve[n - 1].date)}</text>
                <text x="${padL + 8}" y="${padT + 10}" fill="${stratColor}" font-size="11" font-weight="700">● Strategy Equity (KES ${Math.round(lastStrat).toLocaleString()})</text>
                <text x="${padL + 245}" y="${padT + 10}" fill="#94a3b8" font-size="11">--- Buy &amp; Hold (KES ${Math.round(curve[n - 1].buy_hold).toLocaleString()})</text>
            </svg>
        `;
    }

    function reasonBadge(reason) {
        if (reason === 'TP_HIT') return '<span style="padding:2px 6px;border-radius:4px;background:rgba(38,166,154,0.2);color:#5eead4;font-size:11px;font-weight:700;">TP HIT</span>';
        if (reason === 'STOP_LOSS') return '<span style="padding:2px 6px;border-radius:4px;background:rgba(239,83,80,0.2);color:#fca5a5;font-size:11px;font-weight:700;">STOP LOSS</span>';
        if (reason === 'CHOCH_EXIT') return '<span style="padding:2px 6px;border-radius:4px;background:rgba(245,158,11,0.2);color:#fcd34d;font-size:11px;font-weight:700;">CHoCH EXIT</span>';
        return '<span style="padding:2px 6px;border-radius:4px;background:rgba(56,189,248,0.2);color:#7dd3fc;font-size:11px;font-weight:700;">OPEN</span>';
    }

    window.__nseBacktestModal = {
        showLoading: function(msg) {
            panel.innerHTML = `
                <div style="padding:36px 20px;text-align:center;">
                    <div style="font-size:15px;font-weight:700;color:#38bdf8;margin-bottom:8px;">Running Zero-Lookahead Strategy Backtest...</div>
                    <div style="color:#94a3b8;font-size:12px;">${esc(msg || 'Evaluating Close-Line Top-Down 1W + 1D bars')}</div>
                </div>
            `;
            backdrop.style.display = 'flex';
        },
        showResult: function(res) {
            if (!res || !res.ok) {
                panel.innerHTML = `
                    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
                        <strong style="color:#fca5a5;">Backtest Unavailable</strong>
                        <button id="nse-bt-close" style="background:#1e293b;border:none;color:#e2e8f0;padding:5px 10px;border-radius:5px;cursor:pointer;">Close</button>
                    </div>
                    <div style="color:#cbd5e1;">${esc((res && res.error) || 'Unknown backtest error')}</div>
                `;
                document.getElementById('nse-bt-close').onclick = () => { backdrop.style.display = 'none'; };
                backdrop.style.display = 'flex';
                return;
            }

            const feeDrag = (Number(res.gross_return_pct || 0) - Number(res.net_return_pct || 0)).toFixed(2);
            const tradesHtml = (res.trades || []).length ? (res.trades || []).map(t => `
                <tr style="border-bottom:1px solid #1e293b;">
                    <td style="padding:6px 7px;color:#cbd5e1;">${esc(t.entry_date)}</td>
                    <td style="padding:6px 7px;color:#cbd5e1;">${esc(t.exit_date)}</td>
                    <td style="padding:6px 7px;text-align:right;">${Number(t.entry_price).toFixed(2)}</td>
                    <td style="padding:6px 7px;text-align:right;">${Number(t.exit_price).toFixed(2)}</td>
                    <td style="padding:6px 7px;text-align:right;color:${pctColor(t.gross_return_pct)};">${fmtPct(t.gross_return_pct)}</td>
                    <td style="padding:6px 7px;text-align:right;font-weight:700;color:${pctColor(t.net_return_pct)};">${fmtPct(t.net_return_pct)}</td>
                    <td style="padding:6px 7px;text-align:right;color:${pctColor(t.r_multiple)};">${Number(t.r_multiple) >= 0 ? '+' : ''}${Number(t.r_multiple).toFixed(2)}R</td>
                    <td style="padding:6px 7px;text-align:right;color:#94a3b8;">${esc(t.bars_held)}d</td>
                    <td style="padding:6px 7px;">${reasonBadge(t.exit_reason)}</td>
                    <td style="padding:6px 7px;color:#94a3b8;font-size:11px;">${esc(t.entry_setup)}</td>
                </tr>
            `).join('') : '<tr><td colspan="10" style="padding:14px;text-align:center;color:#94a3b8;">No qualifying 1W+1D bullish setups triggered in this window (stayed in cash).</td></tr>';

            panel.innerHTML = `
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;border-bottom:1px solid #1e293b;padding-bottom:10px;gap:10px;flex-wrap:wrap;">
                    <div>
                        <div style="font-size:16px;font-weight:700;color:#f8fafc;">
                            Strategy Backtest — NSEKE:${esc(res.symbol)}
                        </div>
                        <div style="font-size:11px;color:#94a3b8;margin-top:2px;">
                            ${esc(res.period_start)} → ${esc(res.period_end)} (${esc(res.bars_tested)} 2H bars) • 4-TF All-Bullish (1W+1D+4H+2H) + 4-TF AOI • 2H Entry • Fee: ${esc(res.fee_pct_per_side)}%/side
                        </div>
                    </div>
                    <div style="display:flex;align-items:center;gap:8px;">
                        <button id="nse-bt-bench" style="background:#0ea5e9;border:none;color:#020617;padding:6px 11px;border-radius:5px;cursor:pointer;font-weight:700;font-size:12px;">Benchmark Top 12 NSE</button>
                        <button id="nse-bt-close" style="background:#1e293b;border:none;color:#e2e8f0;padding:6px 11px;border-radius:5px;cursor:pointer;font-weight:600;">Close</button>
                    </div>
                </div>

                <div style="display:grid;grid-template-columns:repeat(6,1fr);gap:8px;margin-bottom:12px;">
                    <div style="background:#0d1117;border:1px solid #1e293b;border-radius:6px;padding:8px 10px;">
                        <div style="font-size:10px;color:#94a3b8;text-transform:uppercase;">Net Return</div>
                        <div style="font-size:15px;font-weight:700;color:${pctColor(res.net_return_pct)};margin-top:2px;">${fmtPct(res.net_return_pct)}</div>
                        <div style="font-size:10px;color:#64748b;">KES ${Math.round(res.final_equity).toLocaleString()}</div>
                    </div>
                    <div style="background:#0d1117;border:1px solid #1e293b;border-radius:6px;padding:8px 10px;">
                        <div style="font-size:10px;color:#94a3b8;text-transform:uppercase;">Gross (0% Fee)</div>
                        <div style="font-size:15px;font-weight:700;color:${pctColor(res.gross_return_pct)};margin-top:2px;">${fmtPct(res.gross_return_pct)}</div>
                        <div style="font-size:10px;color:#f59e0b;">Fee drag: -${feeDrag}%</div>
                    </div>
                    <div style="background:#0d1117;border:1px solid #1e293b;border-radius:6px;padding:8px 10px;">
                        <div style="font-size:10px;color:#94a3b8;text-transform:uppercase;">Buy &amp; Hold</div>
                        <div style="font-size:15px;font-weight:700;color:${pctColor(res.buy_hold_return_pct)};margin-top:2px;">${fmtPct(res.buy_hold_return_pct)}</div>
                        <div style="font-size:10px;color:#64748b;">Same window</div>
                    </div>
                    <div style="background:#0d1117;border:1px solid #1e293b;border-radius:6px;padding:8px 10px;">
                        <div style="font-size:10px;color:#94a3b8;text-transform:uppercase;">Win Rate</div>
                        <div style="font-size:15px;font-weight:700;color:#38bdf8;margin-top:2px;">${Number(res.win_rate_pct).toFixed(1)}%</div>
                        <div style="font-size:10px;color:#64748b;">${esc(res.wins)}W / ${esc(res.losses)}L (${esc(res.total_trades)})</div>
                    </div>
                    <div style="background:#0d1117;border:1px solid #1e293b;border-radius:6px;padding:8px 10px;">
                        <div style="font-size:10px;color:#94a3b8;text-transform:uppercase;">Profit Factor</div>
                        <div style="font-size:15px;font-weight:700;color:#fbbf24;margin-top:2px;">${Number(res.profit_factor).toFixed(2)}</div>
                        <div style="font-size:10px;color:#64748b;">Avg R: ${Number(res.avg_r_multiple) >= 0 ? '+' : ''}${Number(res.avg_r_multiple).toFixed(2)}R</div>
                    </div>
                    <div style="background:#0d1117;border:1px solid #1e293b;border-radius:6px;padding:8px 10px;">
                        <div style="font-size:10px;color:#94a3b8;text-transform:uppercase;">Max Drawdown</div>
                        <div style="font-size:15px;font-weight:700;color:#f87171;margin-top:2px;">-${Number(res.max_drawdown_pct).toFixed(1)}%</div>
                        <div style="font-size:10px;color:#64748b;">Avg hold: ${esc(res.avg_bars_held)}d</div>
                    </div>
                </div>

                <div style="margin-bottom:12px;">${renderEquitySvg(res.equity_curve)}</div>

                <div style="font-weight:700;color:#f8fafc;margin-bottom:6px;font-size:12px;">Simulated Trade Log (Strict Zero-Lookahead, 4-TF All-Bullish + 4-TF AOI, Next-2H Open Entry)</div>
                <div style="max-height:240px;overflow-y:auto;border:1px solid #1e293b;border-radius:6px;">
                    <table style="width:100%;border-collapse:collapse;font-size:11.5px;">
                        <thead>
                            <tr style="border-bottom:1px solid #334155;color:#94a3b8;background:#0d1117;text-align:left;">
                                <th style="padding:6px 7px;">Entry</th>
                                <th style="padding:6px 7px;">Exit</th>
                                <th style="padding:6px 7px;text-align:right;">In</th>
                                <th style="padding:6px 7px;text-align:right;">Out</th>
                                <th style="padding:6px 7px;text-align:right;">Gross</th>
                                <th style="padding:6px 7px;text-align:right;">Net</th>
                                <th style="padding:6px 7px;text-align:right;">R</th>
                                <th style="padding:6px 7px;text-align:right;">Hold</th>
                                <th style="padding:6px 7px;">Reason</th>
                                <th style="padding:6px 7px;">Setup</th>
                            </tr>
                        </thead>
                        <tbody>${tradesHtml}</tbody>
                    </table>
                </div>
            `;

            document.getElementById('nse-bt-close').onclick = () => { backdrop.style.display = 'none'; };
            document.getElementById('nse-bt-bench').onclick = () => {
                window.__nseBacktestModal.showLoading('Benchmarking Top 12 NSE Tickers (1W+1D+4H+2H + 4-TF AOI)...');
                emitAction('benchmark');
            };
            backdrop.style.display = 'flex';
        },
        showBenchmark: function(bench) {
            const rowsHtml = (bench.rows || []).map(r => `
                <tr class="nse-bt-row" data-sym="${esc(r.symbol)}" style="border-bottom:1px solid #1e293b;cursor:pointer;">
                    <td style="padding:7px 8px;font-weight:700;color:#fbbf24;">${esc(r.symbol)}</td>
                    <td style="padding:7px 8px;text-align:right;">${esc(r.trades)}</td>
                    <td style="padding:7px 8px;text-align:right;color:#38bdf8;">${Number(r.win_rate_pct).toFixed(1)}%</td>
                    <td style="padding:7px 8px;text-align:right;font-weight:700;color:${pctColor(r.net_return_pct)};">${fmtPct(r.net_return_pct)}</td>
                    <td style="padding:7px 8px;text-align:right;color:${pctColor(r.gross_return_pct)};">${fmtPct(r.gross_return_pct)}</td>
                    <td style="padding:7px 8px;text-align:right;color:${pctColor(r.buy_hold_return_pct)};">${fmtPct(r.buy_hold_return_pct)}</td>
                    <td style="padding:7px 8px;text-align:right;color:#fbbf24;">${Number(r.profit_factor).toFixed(2)}</td>
                    <td style="padding:7px 8px;text-align:right;color:#f87171;">-${Number(r.max_drawdown_pct).toFixed(1)}%</td>
                    <td style="padding:7px 8px;text-align:right;color:${pctColor(r.avg_r_multiple)};">${Number(r.avg_r_multiple) >= 0 ? '+' : ''}${Number(r.avg_r_multiple).toFixed(2)}R</td>
                </tr>
            `).join('');

            panel.innerHTML = `
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;border-bottom:1px solid #1e293b;padding-bottom:10px;">
                    <div>
                        <div style="font-size:16px;font-weight:700;color:#f8fafc;">
                            NSE Top-12 Strategy Backtest Benchmark
                        </div>
                        <div style="font-size:11px;color:#94a3b8;margin-top:2px;">
                            ${esc(bench.lookback_bars)} 2H bars • 4-TF All-Bullish (1W+1D+4H+2H) + 4-TF AOI • Fee: ${esc(bench.fee_pct_per_side)}%/side • Click any ticker row to inspect its equity curve &amp; trades
                        </div>
                    </div>
                    <button id="nse-bt-close" style="background:#1e293b;border:none;color:#e2e8f0;padding:6px 11px;border-radius:5px;cursor:pointer;font-weight:600;">Close</button>
                </div>

                <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-bottom:12px;">
                    <div style="background:#0d1117;border:1px solid #1e293b;border-radius:6px;padding:8px 10px;">
                        <div style="font-size:10px;color:#94a3b8;text-transform:uppercase;">Avg Win Rate</div>
                        <div style="font-size:15px;font-weight:700;color:#38bdf8;margin-top:2px;">${Number(bench.avg_win_rate_pct).toFixed(1)}%</div>
                    </div>
                    <div style="background:#0d1117;border:1px solid #1e293b;border-radius:6px;padding:8px 10px;">
                        <div style="font-size:10px;color:#94a3b8;text-transform:uppercase;">Avg Net Return (After 4.2% RT Fee)</div>
                        <div style="font-size:15px;font-weight:700;color:${pctColor(bench.avg_net_return_pct)};margin-top:2px;">${fmtPct(bench.avg_net_return_pct)}</div>
                    </div>
                    <div style="background:#0d1117;border:1px solid #1e293b;border-radius:6px;padding:8px 10px;">
                        <div style="font-size:10px;color:#94a3b8;text-transform:uppercase;">Avg Max Drawdown</div>
                        <div style="font-size:15px;font-weight:700;color:#f87171;margin-top:2px;">-${Number(bench.avg_max_drawdown_pct).toFixed(1)}%</div>
                    </div>
                </div>

                <table style="width:100%;border-collapse:collapse;font-size:12px;">
                    <thead>
                        <tr style="border-bottom:1px solid #334155;color:#94a3b8;background:#0d1117;text-align:left;">
                            <th style="padding:7px 8px;">Ticker</th>
                            <th style="padding:7px 8px;text-align:right;">Trades</th>
                            <th style="padding:7px 8px;text-align:right;">Win %</th>
                            <th style="padding:7px 8px;text-align:right;">Net %</th>
                            <th style="padding:7px 8px;text-align:right;">Gross %</th>
                            <th style="padding:7px 8px;text-align:right;">B&amp;H %</th>
                            <th style="padding:7px 8px;text-align:right;">PF</th>
                            <th style="padding:7px 8px;text-align:right;">Max DD</th>
                            <th style="padding:7px 8px;text-align:right;">Avg R</th>
                        </tr>
                    </thead>
                    <tbody>${rowsHtml}</tbody>
                </table>
            `;

            document.getElementById('nse-bt-close').onclick = () => { backdrop.style.display = 'none'; };
            panel.querySelectorAll('.nse-bt-row').forEach(tr => {
                tr.onclick = () => {
                    const sym = tr.getAttribute('data-sym');
                    if (sym) {
                        window.__nseBacktestModal.showLoading('Running backtest for ' + sym + '...');
                        emitAction('ticker:' + sym);
                    }
                };
            });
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
        self._scan_task: Optional[asyncio.Task] = None
        self._screener_cache: Optional[Dict[str, ScreenerRow]] = None
        self._table_row_ids: Dict[str, int] = {}

        # Replay state
        self.replay_active: bool = False
        self.replay_index: int = 0
        self.full_df: pd.DataFrame = pd.DataFrame()
        self.enriched_df: pd.DataFrame = pd.DataFrame()
        self.mtf_df: pd.DataFrame = pd.DataFrame()
        self.last_source: str = "cache"
        self._current_strategy_drawings: List[Dict[str, Any]] = []
        self._current_mtf_strategy_drawings: List[Dict[str, Any]] = []
        self._current_strategy_markers: List[Dict[str, Any]] = []
        self._current_mtf_strategy_markers: List[Dict[str, Any]] = []
        self._current_strategy_state: str = ""
        self._current_buy_plan: Dict[str, Any] = {}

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

    @staticmethod
    def _safe_set_textbox(widget: Any, text: str) -> None:
        """Escape text via JSON so quotes/newlines/backslashes never break JS evaluation."""
        clean = str(text or "").replace("\r", " ").replace("\n", " ").strip()
        widget.value = clean
        widget.run_script(f";if ({widget.id}) {widget.id}.innerText = {json.dumps(clean)};")

    @staticmethod
    def _safe_set_button(widget: Any, text: str) -> None:
        """Escape button text via JSON so quotes/special chars never break JS evaluation."""
        clean = str(text or "")
        widget.run_script(
            f";if ({widget.id} && {widget.id}.elem) {widget.id}.elem.innerText = {json.dumps(clean)};"
        )

    @staticmethod
    def _safe_js_label(text: str) -> str:
        """Strip characters that break lightweight-charts' unescaped watermark/legend JS strings."""
        return str(text or "").replace("\\", "/").replace("'", "").replace('"', "").replace("\n", " ").replace("\r", " ")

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
            background_color=CHROME_BG,
            hover_background_color="#2a2e39",
            click_background_color="#363a45",
            active_background_color="#2962ff",
            muted_background_color="rgba(41, 98, 255, 0.22)",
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
            "redo_lines_btn",
            "Redo",
            separator=False,
            align="left",
            toggle=False,
            func=self._on_redo_lines,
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
            "backtest_btn",
            "Backtest",
            separator=False,
            align="left",
            toggle=False,
            func=self._on_open_backtest_panel,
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

        # Harden Table click handler against stale row IDs (double-click / rapid click during refresh)
        def _safe_table_handler(r_id: str, c_id: Optional[str] = None) -> None:
            try:
                row = self.table.get(int(r_id))
            except (TypeError, ValueError):
                row = None
            if row is not None:
                self._on_table_row_click(row)

        self.chart.win.handlers[self.table.id] = _safe_table_handler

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

        # Install floating Top-Down Strategy & Backtest Modals + scrollable topbar ticker menu CSS
        self.chart.run_script(_STRATEGY_MODAL_JS, run_last=True)
        self.chart.run_script(_BACKTEST_MODAL_JS, run_last=True)
        self.chart.win.handlers["nse_backtest_action"] = self._on_backtest_action
        self.chart.run_script(
            """
            ;(function() {
                if (document.getElementById('nse-custom-ui-css')) return;
                const st = document.createElement('style');
                st.id = 'nse-custom-ui-css';
                st.textContent = `
                    body, html {
                        background: #131722 !important;
                        color: #d1d4dc !important;
                        font-family: -apple-system, BlinkMacSystemFont, "Trebuchet MS", Roboto, "Segoe UI", sans-serif !important;
                        -webkit-font-smoothing: antialiased;
                    }
                    /* TradingView Supercharts Topbar (compact so right price/status never clips) */
                    .topbar {
                        background: #1e222d !important;
                        border-bottom: 1px solid #2a2e39 !important;
                        min-height: 36px !important;
                        padding: 0 4px !important;
                        gap: 1px !important;
                    }
                    .topbar-button, .topbar-switcher-item, .topbar-menu-button {
                        border-radius: 4px !important;
                        font-size: 11px !important;
                        font-weight: 500 !important;
                        padding: 2px 5px !important;
                        letter-spacing: 0px !important;
                        transition: background 0.12s ease, color 0.12s ease !important;
                    }
                    .topbar-textbox {
                        font-size: 11px !important;
                        white-space: nowrap !important;
                        color: #d1d4dc !important;
                    }
                    /* Keep OHLC legend cleanly offset below live price pill and clear of left drawing rail */
                    .legend {
                        left: 52px !important;
                        top: 38px !important;
                    }
                    .topbar-button:hover, .topbar-switcher-item:hover {
                        background: #2a2e39 !important;
                        color: #ffffff !important;
                    }
                    .topbar-menu {
                        background: #1e222d !important;
                        max-height: 72vh !important;
                        overflow-y: auto !important;
                        border: 1px solid #363a45 !important;
                        border-radius: 7px !important;
                        box-shadow: 0 12px 32px rgba(0,0,0,0.72) !important;
                        min-width: 118px !important;
                        padding: 4px !important;
                    }
                    .topbar-menu::-webkit-scrollbar, ::-webkit-scrollbar { width: 6px; height: 6px; }
                    .topbar-menu::-webkit-scrollbar-track, ::-webkit-scrollbar-track { background: #131722; }
                    .topbar-menu::-webkit-scrollbar-thumb, ::-webkit-scrollbar-thumb { background: #363a45; border-radius: 3px; }
                    .topbar-menu::-webkit-scrollbar-thumb:hover, ::-webkit-scrollbar-thumb:hover { background: #4c525e; }

                    /* TradingView Left Drawing Rail */
                    .toolbox {
                        background: rgba(30, 34, 45, 0.94) !important;
                        border: 1px solid #2a2e39 !important;
                        border-radius: 8px !important;
                        padding: 4px 3px !important;
                        margin: 8px 0 0 6px !important;
                        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.45) !important;
                        backdrop-filter: blur(6px);
                        gap: 3px !important;
                    }
                    .toolbox-button {
                        width: 30px !important;
                        height: 30px !important;
                        border-radius: 6px !important;
                        display: flex !important;
                        align-items: center !important;
                        justify-content: center !important;
                        transition: background 0.12s ease, transform 0.1s ease !important;
                        cursor: pointer !important;
                    }
                    .toolbox-button:hover {
                        background: #2a2e39 !important;
                    }
                    .toolbox-button.active-toolbox-button {
                        background: rgba(41, 98, 255, 0.24) !important;
                        box-shadow: inset 0 0 0 1px #2962ff !important;
                    }
                    .toolbox-button svg {
                        width: 20px !important;
                        height: 20px !important;
                    }

                    /* TradingView Right Watchlist / Screener Table */
                    table {
                        border-collapse: collapse !important;
                        font-variant-numeric: tabular-nums !important;
                        font-size: 11.5px !important;
                    }
                    table tr {
                        transition: background 0.1s ease !important;
                        border-bottom: 1px solid rgba(42, 46, 57, 0.45) !important;
                    }
                    table tr:hover {
                        background: #1e222d !important;
                    }
                    table th {
                        background: #1e222d !important;
                        color: #787b86 !important;
                        font-weight: 600 !important;
                        font-size: 10.5px !important;
                        text-transform: uppercase !important;
                        letter-spacing: 0.4px !important;
                    }
                `;
                document.head.appendChild(st);
            })();
            """,
            run_last=True,
        )

        # Search-anywhere event (type any NSE ticker on the keyboard + Enter)
        self.chart.events.search += self._on_search

        # Keyboard shortcuts
        self.chart.hotkey("alt", ("1", "2", "3", "4", "5"), self._on_timeframe_hotkey)
        self.chart.hotkey("alt", "r", lambda _key: self._on_refresh(self.chart))
        self.chart.hotkey("alt", "n", lambda _key: self._on_replay_step(self.chart))
        self.chart.hotkey("alt", "s", lambda _key: self._on_open_strategy_panel(self.chart))
        self.chart.hotkey("alt", "b", lambda _key: asyncio.create_task(self._on_open_backtest_panel(self.chart)))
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
                    self._safe_js_label(f"No data for NSEKE:{self.symbol} ({self.timeframe})"),
                    font_size=24,
                )
                self._update_status_text(custom=f"NSEKE:{self.symbol} ({self.timeframe}) — no TradingView data")
                return

            self.replay_active = False
            self._safe_set_button(self.chart.topbar["replay_btn"], "Replay")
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
        if not getattr(self.chart, "_interval", 0):
            self.chart._interval = 86400
        self.chart.clear_markers()

        # Analyze market structure & compute structural Buy Zone on active timeframe
        tf_analysis = analyze_timeframe_df(df, self.timeframe)
        self._current_strategy_state = tf_analysis.state
        self._current_buy_plan = compute_buy_plan(tf_analysis)

        if self.auto_strategy_lines:
            strat_drawings, strat_markers = generate_strategy_overlay(df, self.timeframe, tf_analysis)
            self._current_strategy_drawings = strat_drawings
            self._current_strategy_markers = strat_markers
            if strat_markers and not self.drawings.hidden:
                self.chart.marker_list(strat_markers)
        else:
            self._current_strategy_drawings = []
            self._current_strategy_markers = []

        self.chart.watermark(
            self._safe_js_label(f"NSEKE : {self.symbol}  •  {self.timeframe}"),
            font_size=34,
            color="rgba(180, 188, 208, 0.14)",
        )
        self.chart.legend(
            visible=True,
            ohlc=True,
            percent=True,
            lines=True,
            text=self._safe_js_label(f"NSEKE:{self.symbol} ({self.timeframe}) [{tf_analysis.state}]"),
            color=TEXT_COLOR,
            font_size=11,
            color_based_on_candle=True,
        )

        # Render always-visible TradingView-style Ticker + Live Price header pill (clear of left drawing rail)
        last_c = float(df["close"].iloc[-1])
        prev_c = float(df["close"].iloc[-2]) if len(df) >= 2 else last_c
        chg_abs = last_c - prev_c
        chg_pct = (chg_abs / prev_c * 100.0) if prev_c else 0.0
        st_color = (
            "#089981" if tf_analysis.structure == "BULLISH"
            else ("#f23645" if tf_analysis.structure == "BEARISH" else "#94a3b8")
        )
        chg_color = "#089981" if chg_abs >= 0 else "#f23645"
        hdr_payload = json.dumps({
            "sym": self.symbol,
            "tf": self.timeframe,
            "price": f"KES {last_c:.2f}",
            "chg": f"{chg_abs:+.2f} ({chg_pct:+.2f}%)",
            "chgColor": chg_color,
            "state": tf_analysis.state,
            "stColor": st_color,
        })
        self.chart.run_script(
            f"""
            ;(function() {{
                const h = {self.chart.id};
                if (!h || !h.div) return;
                let pill = h.div.querySelector('.nse-live-price-pill');
                if (!pill) {{
                    pill = document.createElement('div');
                    pill.className = 'nse-live-price-pill';
                    pill.style.cssText = (
                        'position:absolute;left:52px;top:8px;z-index:1600;pointer-events:none;' +
                        'display:flex;align-items:center;gap:8px;padding:4px 10px;' +
                        'background:rgba(19,23,34,0.86);border:1px solid #2a2e39;border-radius:6px;' +
                        'font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;' +
                        'font-variant-numeric:tabular-nums;backdrop-filter:blur(4px);'
                    );
                    h.div.appendChild(pill);
                }}
                const d = {hdr_payload};
                pill.innerHTML = (
                    `<span style="font-weight:700;font-size:13px;color:#f8fafc;">NSEKE:${{d.sym}}</span>` +
                    `<span style="font-size:11px;color:#787b86;font-weight:600;">${{d.tf}}</span>` +
                    `<span style="font-weight:700;font-size:14px;color:#ffffff;">${{d.price}}</span>` +
                    `<span style="font-weight:600;font-size:12px;color:${{d.chgColor}};">${{d.chg}}</span>` +
                    `<span style="font-size:10.5px;font-weight:700;padding:1px 6px;border-radius:4px;background:rgba(255,255,255,0.06);color:${{d.stColor}};border:1px solid ${{d.stColor}}55;">${{d.state}}</span>`
                );
            }})();
            """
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
            if not getattr(self.mtf_chart, "_interval", 0):
                self.mtf_chart._interval = 86400
            self.mtf_chart.clear_markers()

            mtf_analysis = analyze_timeframe_df(df, self.mtf_timeframe)
            mtf_extra = None
            if self.auto_strategy_lines:
                mtf_extra, mtf_markers = generate_strategy_overlay(df, self.mtf_timeframe, mtf_analysis)
                self._current_mtf_strategy_drawings = mtf_extra
                self._current_mtf_strategy_markers = mtf_markers
                if mtf_markers and not self.drawings.hidden:
                    self.mtf_chart.marker_list(mtf_markers)
            else:
                self._current_mtf_strategy_drawings = []
                self._current_mtf_strategy_markers = []

            self._apply_chart_mode(self.mtf_chart, df, is_main=False)

            self._safe_set_textbox(
                self.mtf_chart.topbar["mtf_label"],
                f"MTF: {self.symbol} ({self.mtf_timeframe})",
            )
            self.mtf_chart.watermark(
                self._safe_js_label(f"{self.symbol} • {self.mtf_timeframe}"),
                font_size=24,
                color="rgba(180, 188, 208, 0.14)",
            )
            self.mtf_chart.legend(
                visible=True,
                ohlc=True,
                percent=True,
                lines=False,
                text=self._safe_js_label(f"{self.symbol} ({self.mtf_timeframe}) [{mtf_analysis.state}]"),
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
            markers = self._current_strategy_markers if is_main else self._current_mtf_strategy_markers
            if self.auto_strategy_lines and not self.drawings.hidden and markers:
                line.marker_list(markers)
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
                self._safe_set_textbox(self.osc_chart.topbar["osc_info"], f"RSI(14): {latest:.1f}")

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
                self._safe_set_textbox(
                    self.osc_chart.topbar["osc_info"],
                    f"MACD(12,26,9): {macd_df['MACD'].iloc[-1]:.2f}",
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
                self._safe_set_textbox(
                    self.osc_chart.topbar["osc_info"],
                    f"ATR(14): KES {sub['ATR 14'].iloc[-1]:.2f}",
                )

    # ------------------------------------------------------------------
    # Screener / Watchlist table
    # ------------------------------------------------------------------
    def _highlight_active_screener_row(self) -> None:
        """Fast O(1) active-row highlight update without re-scanning SQLite or rebuilding rows."""
        if not self._table_row_ids:
            return
        with self.chart.win.bulk_run:
            for sym, row_id in self._table_row_ids.items():
                row = self.table.get(row_id)
                if row is None:
                    continue
                bg = "rgba(41, 98, 255, 0.35)" if sym == self.symbol else "transparent"
                row.background_color("Ticker", bg)

    def _populate_screener(self, force_rescan: bool = True) -> None:
        cached = self.loader.list_cached_symbols("1D")
        ordered: List[str] = []
        for s in self.tickers + cached:
            if s not in ordered:
                ordered.append(s)

        if force_rescan or self._screener_cache is None:
            self._screener_cache = {
                r.symbol: r
                for r in scan_cached_nse(
                    self.loader, symbols=ordered, timeframe="1D", signal_threshold=5.0
                )
            }
        scanned = self._screener_cache

        # Sort so active BUY/SELL signals (|score| > 5.0) appear first, then other cached tickers, then uncached
        def _sort_key(sym: str):
            r = scanned.get(sym)
            if r is None:
                return (2, 0.0, ordered.index(sym))
            has_sig = 0 if r.signal != "--" else 1
            return (has_sig, -abs(r.strategy_score), ordered.index(sym))

        display_order = sorted(ordered, key=_sort_key)

        # Batch all ~500 table JS operations into a single WebView evaluate_js roundtrip
        self._table_row_ids.clear()
        with self.chart.win.bulk_run:
            self.table.clear()
            for idx, sym in enumerate(display_order, start=1):
                row_data = scanned.get(sym)
                if row_data is None:
                    row = self.table.new_row(sym, "--", "--", "--", "CLICK", id=idx)
                    self._table_row_ids[sym] = idx
                    if sym == self.symbol:
                        row.background_color("Ticker", "rgba(41, 98, 255, 0.35)")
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
                    id=idx,
                )
                self._table_row_ids[sym] = idx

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
            self._safe_set_textbox(self.chart.topbar["status"], custom)
            return

        active_df = (
            self.enriched_df.iloc[: self.replay_index]
            if self.replay_active and self.replay_index > 0
            else self.enriched_df
        )
        n_drawings = self.drawings.count(self.symbol)

        if active_df.empty:
            self._safe_set_textbox(
                self.chart.topbar["status"], f"{self.symbol} | Drawings: {n_drawings}"
            )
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

        plan = self._current_buy_plan or {}
        if plan.get("aoi_price") is not None and plan.get("buy_low") is not None:
            plan_part = f" | AOI Buy: {plan['buy_low']:.2f}-{plan['buy_high']:.2f}"
        elif plan.get("buy_low") is not None and plan.get("buy_high") is not None:
            plan_part = f" | Buy: {plan['buy_low']:.2f}-{plan['buy_high']:.2f}"
        elif plan.get("action") == "WAIT_BEARISH" and plan.get("breakout_trigger") is not None:
            aoi_p = plan.get("aoi_price")
            plan_part = f" | AOI Resist {aoi_p:.2f} / Wait >{plan['breakout_trigger']:.2f}" if aoi_p else f" | Wait >{plan['breakout_trigger']:.2f}"
        else:
            plan_part = ""

        self._safe_set_textbox(
            self.chart.topbar["status"],
            f"{price_part}{plan_part} | {mode_part} | Drawings: {n_drawings}{alert_part}",
        )

    # ------------------------------------------------------------------
    # Event handlers
    # ------------------------------------------------------------------
    def _switch_symbol(self, new_symbol: str) -> None:
        sym = re.sub(r"[^A-Z0-9._:-]", "", str(new_symbol or "").strip().upper())
        if not sym:
            return
        if ":" in sym:
            sym = sym.split(":", 1)[1].strip()
        if not sym:
            return

        self.symbol = sym
        added_new = False
        if sym not in self.tickers:
            self.tickers.insert(0, sym)
            self.chart.topbar["symbol"].update_items(*self.tickers)
            added_new = True

        self._set_menu_ui(self.chart.topbar["symbol"], sym)
        self._load_main_chart(force_refresh=False)
        if not self.full_df.empty:
            self._load_mtf_chart(force_refresh=False)
        else:
            self.mtf_df = pd.DataFrame()
            self.mtf_chart.set(pd.DataFrame())
            self.mtf_chart.clear_markers()
            self.mtf_chart.watermark(
                self._safe_js_label(f"{sym} (No TradingView data)"), font_size=18
            )
        # Fast highlight update on normal switches; only rescan screener when new/live data fetched
        if added_new or self.last_source == "live" or not self._table_row_ids:
            self._populate_screener(force_rescan=True)
        else:
            self._highlight_active_screener_row()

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
            if self._close_line_main is not None:
                self._close_line_main.clear_markers()
            if self._close_line_mtf is not None:
                self._close_line_mtf.clear_markers()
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

    def _on_redo_lines(self, _chart: Chart) -> None:
        """
        Force-cancel any stuck drawing tool, refresh OHLCV if stale, and cleanly
        recalculate & redraw all structure lines, AOI, markers, and price headers
        from scratch on both Main and MTF charts.
        """
        # Cancel any stuck interactive drawing tool state in JS first
        for target in (self.chart, self.mtf_chart):
            target.run_script(
                f"""
                ;(function() {{
                    try {{
                        const dt = {target.id}.toolBox && {target.id}.toolBox._drawingTool;
                        if (dt) {{
                            dt._isDrawing = false;
                            dt._activeDrawing = null;
                            if (dt.stopDrawing) dt.stopDrawing();
                        }}
                    }} catch (e) {{}}
                }})();
                """
            )
        self.auto_strategy_lines = True
        self._safe_set_button(self.chart.topbar["auto_lines_btn"], "Auto: ON")
        if self.drawings.hidden:
            self.drawings.hidden = False
            self._safe_set_button(self.chart.topbar["hide_btn"], "Hide")
        self._update_status_text(custom=f"Redoing structure lines for NSEKE:{self.symbol} ({self.timeframe})...")
        self._load_main_chart(force_refresh=True)
        self._load_mtf_chart(force_refresh=True)
        self._on_reset_chart(self.chart)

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
        self._update_status_text(custom=f"Syncing stale TFs & analyzing 5-TF structure for {self.symbol}...")
        self._set_spinner(self.chart, True)
        try:
            # Auto-refresh any stale timeframes for this ticker before scoring 5-TF structure
            self.loader.refresh_all_timeframes(self.symbol, only_stale=True, pause_sec=0.1)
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

    async def _on_open_backtest_panel(self, _chart: Chart) -> None:
        sym = self.symbol
        self._update_status_text(custom=f"Running historical backtest for {sym}...")
        self._set_spinner(self.chart, True)
        self.chart.run_script(
            f";if (window.__nseBacktestModal) window.__nseBacktestModal.showLoading({json.dumps(f'Backtesting NSEKE:{sym} (4-TF 1W+1D+4H+2H + AOI, 2H entry)...')});"
        )
        try:
            res = await asyncio.to_thread(run_backtest, self.loader, sym)
            if self.chart.is_alive:
                payload = json.dumps(res)
                self.chart.run_script(
                    f";if (window.__nseBacktestModal) window.__nseBacktestModal.showResult({payload});"
                )
        except Exception as exc:
            logger.exception("Backtest failed for %s: %s", sym, exc)
            self._update_status_text(custom=f"Backtest error: {exc}")
            return
        finally:
            if self.chart.is_alive:
                self._set_spinner(self.chart, False)
        self._update_status_text()

    async def _on_backtest_action(self, action: str = "") -> None:
        act = str(action or "").strip()
        if not act:
            return
        self._set_spinner(self.chart, True)
        try:
            if act == "benchmark":
                self._update_status_text(custom="Benchmarking Top 12 NSE tickers...")
                bench = await asyncio.to_thread(backtest_watchlist, self.loader)
                if self.chart.is_alive:
                    self.chart.run_script(
                        f";if (window.__nseBacktestModal) window.__nseBacktestModal.showBenchmark({json.dumps(bench)});"
                    )
            elif act.startswith("ticker:"):
                sym = act.split(":", 1)[1].strip().upper()
                self._update_status_text(custom=f"Running historical backtest for {sym}...")
                res = await asyncio.to_thread(run_backtest, self.loader, sym)
                if self.chart.is_alive:
                    self.chart.run_script(
                        f";if (window.__nseBacktestModal) window.__nseBacktestModal.showResult({json.dumps(res)});"
                    )
        except Exception as exc:
            logger.exception("Backtest modal action %r failed: %s", act, exc)
            self._update_status_text(custom=f"Backtest error: {exc}")
        finally:
            if self.chart.is_alive:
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
        self._update_status_text(custom=f"Refreshing all 5 TFs for NSEKE:{self.symbol}...")
        self._load_main_chart(force_refresh=True)
        self._load_mtf_chart(force_refresh=True)
        # Keep the remaining timeframes for this ticker in lockstep too
        other_tfs = [tf for tf in TIMEFRAMES if tf not in (self.timeframe, self.mtf_timeframe)]
        self.loader.refresh_all_timeframes(self.symbol, only_stale=True, timeframes=other_tfs, pause_sec=0.1)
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
        try:
            while self.chart.is_alive:
                await asyncio.sleep(self.live_interval_sec)
                if not self.chart.is_alive or not self.live_enabled or self.replay_active or self._scanning_active:
                    continue
                try:
                    sym, tf = self.symbol, self.timeframe
                    df = await asyncio.to_thread(self.loader.refresh, sym, tf, 60, True)
                    if (
                        self.chart.is_alive
                        and df is not None
                        and not df.empty
                        and sym == self.symbol
                        and tf == self.timeframe
                    ):
                        self.full_df = df
                        self.last_source = f"live {datetime.now().strftime('%H:%M')}"
                        self.enriched_df = compute_all_indicators(df)
                        self._render_active_df(self.enriched_df)
                        self._populate_screener(force_rescan=True)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning("Live poll failed for %s (%s): %s", self.symbol, self.timeframe, exc)
        except asyncio.CancelledError:
            return

    def _on_table_footer_click(self, _table, box_id: int) -> None:
        if box_id == 0:
            if self._scanning_active:
                self._update_status_text(custom="Scan already running in background...")
                return
            self._scan_task = asyncio.create_task(self._scan_watchlist_async())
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
                fetched_any = False
                for tf in TIMEFRAMES:
                    if not self.chart.is_alive:
                        return
                    if self.loader.get_sync_info(sym, tf) is None:
                        await asyncio.to_thread(
                            self.loader.get_ohlcv, sym, tf, DEFAULT_FETCH_BARS, False
                        )
                        fetched_any = True
                        await asyncio.sleep(0.15)
                if fetched_any:
                    self._populate_screener(force_rescan=True)
            self._populate_screener(force_rescan=True)
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.warning("Background scan error: %s", exc)
        finally:
            self._scanning_active = False
            if self.chart.is_alive:
                self._set_spinner(self.chart, False)
                self._update_status_text()

    # ------------------------------------------------------------------
    # Launch (hardened async event loop — never crashes on callback errors)
    # ------------------------------------------------------------------
    async def _safe_show_async(self) -> None:
        """
        Resilient replacement for `Chart.show_async()`:
        - Shows the window FIRST so WebView2 renders immediately (no giant 1.5 MB initial eval)
        - Loads initial chart + MTF + batched screener cleanly right after load
        - Catches and logs any event parsing or callback exception instead of killing the app
        """
        self.chart.show(block=False)

        # Load initial data right after window is live so JS enhancers are already installed
        try:
            self._load_main_chart(force_refresh=False)
            self._load_mtf_chart(force_refresh=False)
            self._populate_screener(force_rescan=True)
        except Exception as exc:
            logger.exception("Initial chart load error: %s", exc)
            self._update_status_text(custom=f"Startup warning: {exc}")

        emit_q = Chart.WV.emit_queue
        while self.chart.is_alive:
            while emit_q.empty() and self.chart.is_alive:
                if not Chart.WV.wv_process.is_alive():
                    self.chart.is_alive = False
                    return
                await asyncio.sleep(0.05)

            if not self.chart.is_alive:
                return

            try:
                response = emit_q.get_nowait()
            except Exception:
                continue

            if response == "exit":
                Chart.WV.exit()
                self.chart.is_alive = False
                return

            try:
                if not isinstance(response, str) or "_~_" not in response:
                    logger.warning("Ignoring malformed WebView event: %r", response)
                    continue
                name, raw_args = response.split("_~_", 1)
                func = self.chart.win.handlers.get(name)
                if func is None:
                    logger.warning("No handler registered for event %r", name)
                    continue
                # Preserve JSON payloads intact for drawing saves (don't split on ';;;' inside JSON)
                if name.startswith("save_drawings"):
                    args = [raw_args]
                else:
                    args = raw_args.split(";;;")
                if asyncio.iscoroutinefunction(func):
                    await func(*args)
                else:
                    func(*args)
            except Exception as exc:
                logger.exception("Recovered from UI callback error (%r): %s", response[:120] if isinstance(response, str) else response, exc)
                try:
                    self._update_status_text(custom=f"Recovered from error: {type(exc).__name__}")
                except Exception:
                    pass

    async def _run_async(self) -> None:
        poll_task = asyncio.create_task(self._live_poll_loop())
        try:
            await self._safe_show_async()
        finally:
            self.chart.is_alive = False
            tasks = [poll_task]
            if self._scan_task is not None and not self._scan_task.done():
                tasks.append(self._scan_task)
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            try:
                Chart.WV.exit()
            except Exception:
                pass

    def run(self) -> None:
        asyncio.run(self._run_async())


def main() -> None:
    mp.freeze_support()
    log_path = setup_crash_logging("nse_chart_app")
    install_safe_webview()

    initial_ticker = DEFAULT_TICKER
    if len(sys.argv) >= 2:
        arg = sys.argv[1].strip()
        if arg in ("--ticker", "-t") and len(sys.argv) >= 3:
            initial_ticker = sys.argv[2].strip().upper()
        elif not arg.startswith("-"):
            initial_ticker = arg.upper()
    try:
        app = NSEChartApp(initial_symbol=initial_ticker)
        app.run()
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        logger.exception("Fatal error in NSE Pro Charting Terminal: %s", exc)
        show_error_dialog(
            "NSE Pro Charting Terminal — Startup Error",
            f"The charting terminal encountered an unexpected error:\n\n{exc}\n\n"
            f"Details have been saved to:\n{log_path}",
        )
        raise


if __name__ == "__main__":
    main()
