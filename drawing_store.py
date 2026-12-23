"""
Persistent drawing manager + TradingView-style Drawing Editor (Color, Thickness, Style, Name/Label).

Features:
- Atomic `drawings.json` persistence per ticker (no 30-drawing cap)
- Right-click OR double-click any drawing to edit:
  - Name / Label (rendered live directly on the chart canvas + axis)
  - Line Color (12 TradingView swatches + full custom color picker)
  - Fill Color & Opacity (for Boxes/Zones)
  - Thickness (1px, 2px, 3px, 4px, 5px)
  - Line Style (Solid, Dashed, Dotted, Large Dashed)
  - Delete drawing
- Separates auto-generated strategy drawings (`options.strategy === true`) from manual drawings,
  while automatically promoting a strategy drawing to manual if the user customizes it.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

APP_DIR = Path(__file__).resolve().parent
DEFAULT_DRAWINGS_PATH = APP_DIR / "drawings.json"


# JavaScript injected once per chart to provide:
# 1. Live on-chart text labels for every drawing with `options.text`
# 2. TradingView-style Settings Popup on right-click or double-click of any drawing
# 3. Reliable auto-save on draw, drag, style/thickness/name edit, delete, and Ctrl+Z undo
_TV_DRAWING_ENHANCER_JS = r"""
(function(handler) {
    if (!handler || !handler.toolBox || handler.__nseTVEditorInstalled) return;
    handler.__nseTVEditorInstalled = true;

    const COLORS = [
        '#2962ff', '#089981', '#f23645', '#f59e0b',
        '#ab47bc', '#26c6da', '#ffeb3b', '#ec407a',
        '#4caf50', '#ff9800', '#e2e8f0', '#787b86'
    ];
    const STYLES = [
        { label: 'Solid', short: '━━', val: 0 },
        { label: 'Dotted', short: '···', val: 1 },
        { label: 'Dashed', short: '---', val: 2 },
        { label: 'L-Dash', short: '– –', val: 3 }
    ];

    // Remember user's preferred TradingView drawing defaults (replaces ugly 4px library default!)
    const PREF_KEY = 'nse_tv_draw_prefs_v1';
    let userPrefs = { lineColor: '#2962ff', width: 2, lineStyle: 0 };
    try {
        const saved = JSON.parse(localStorage.getItem(PREF_KEY) || 'null');
        if (saved && saved.lineColor) userPrefs = Object.assign(userPrefs, saved);
    } catch (e) {}

    function savePrefs(patch) {
        if (patch.lineColor) userPrefs.lineColor = patch.lineColor;
        if (patch.width != null) userPrefs.width = Number(patch.width);
        if (patch.lineStyle != null) userPrefs.lineStyle = Number(patch.lineStyle);
        try { localStorage.setItem(PREF_KEY, JSON.stringify(userPrefs)); } catch (e) {}
    }

    function hexToRgba(hex, alpha) {
        const h = String(hex || '#2962ff').replace('#', '');
        if (h.length !== 6) return `rgba(41, 98, 255, ${alpha})`;
        const r = parseInt(h.slice(0, 2), 16);
        const g = parseInt(h.slice(2, 4), 16);
        const b = parseInt(h.slice(4, 6), 16);
        return `rgba(${r}, ${g}, ${b}, ${alpha})`;
    }

    function getCleanDrawOpts(drawType) {
        const base = {
            lineColor: userPrefs.lineColor || '#2962ff',
            width: Math.max(1, Math.min(5, Number(userPrefs.width || 2))),
            lineStyle: Number(userPrefs.lineStyle || 0),
        };
        if (drawType === 'Box') {
            base.width = Math.min(base.width, 2);
            base.fillColor = hexToRgba(base.lineColor, 0.14);
        }
        return base;
    }

    // ------------------------------------------------------------------
    // 0. Style Left ToolBox Rail + Add Tooltips + OHLC Magnet Mode (M)
    // ------------------------------------------------------------------
    let magnetOn = true; // Weak OHLC Magnet ON by default (snaps within 18px of candle O/H/L/C)

    try {
        const tbDiv = handler.toolBox.div;
        if (tbDiv) {
            const toolTips = [
                'Trend Line (Alt+T)',
                'Horizontal Line (Alt+H)',
                'Ray Line (Alt+R)',
                'Supply / Demand Zone Box (Alt+B)',
                'Vertical Line (Alt+V)'
            ];
            const btns = tbDiv.querySelectorAll('.toolbox-button');
            btns.forEach((b, idx) => {
                if (toolTips[idx]) b.title = toolTips[idx];
            });

            // Divider + TradingView Magnet Snap toggle button on the left rail
            const sep = document.createElement('div');
            sep.style.cssText = 'width:22px;height:1px;background:#2a2e39;margin:4px auto;';
            tbDiv.appendChild(sep);

            const magBtn = document.createElement('div');
            magBtn.className = 'toolbox-button nse-magnet-btn';
            magBtn.title = 'Weak Magnet Mode (M) — Snap lines to candle OHLC';
            magBtn.innerHTML = (
                '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
                'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">' +
                '<path d="M6 15v-5a6 6 0 1 1 12 0v5"/>' +
                '<path d="M6 15v3a1 1 0 0 0 1 1h2a1 1 0 0 0 1-1v-3"/>' +
                '<path d="M14 15v3a1 1 0 0 0 1 1h2a1 1 0 0 0 1-1v-3"/>' +
                '<line x1="6" y1="14" x2="10" y2="14"/><line x1="14" y1="14" x2="18" y2="14"/>' +
                '</svg>'
            );
            function syncMagBtn() {
                magBtn.style.color = magnetOn ? '#2962ff' : '#787b86';
                magBtn.style.background = magnetOn ? 'rgba(41, 98, 255, 0.16)' : 'transparent';
                magBtn.title = magnetOn
                    ? 'Magnet Mode: ON (M) — Snapping to candle OHLC'
                    : 'Magnet Mode: OFF (M) — Freehand drawing';
            }
            syncMagBtn();
            magBtn.addEventListener('click', (ev) => {
                ev.stopPropagation();
                magnetOn = !magnetOn;
                syncMagBtn();
            });
            tbDiv.appendChild(magBtn);
            handler.__nseToggleMagnet = () => { magnetOn = !magnetOn; syncMagBtn(); };

            // Undo & Redo buttons for manual drawings on the left rail
            const undoBtn = document.createElement('div');
            undoBtn.className = 'toolbox-button nse-undo-btn';
            undoBtn.title = 'Undo Drawing (Ctrl+Z)';
            undoBtn.innerHTML = (
                '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
                'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">' +
                '<path d="M9 14 4 9l5-5"/><path d="M4 9h10.5a5.5 5.5 0 0 1 0 11H11"/>' +
                '</svg>'
            );
            undoBtn.style.color = '#94a3b8';
            undoBtn.addEventListener('click', (ev) => {
                ev.stopPropagation();
                if (handler.__nseUndoDrawing) handler.__nseUndoDrawing();
            });
            tbDiv.appendChild(undoBtn);

            const redoBtn = document.createElement('div');
            redoBtn.className = 'toolbox-button nse-redo-btn';
            redoBtn.title = 'Redo Drawing (Ctrl+Y)';
            redoBtn.innerHTML = (
                '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
                'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">' +
                '<path d="m15 14 5-5-5-5"/><path d="M20 9H9.5a5.5 5.5 0 0 0 0 11H13"/>' +
                '</svg>'
            );
            redoBtn.style.color = '#94a3b8';
            redoBtn.addEventListener('click', (ev) => {
                ev.stopPropagation();
                if (handler.__nseRedoDrawing) handler.__nseRedoDrawing();
            });
            tbDiv.appendChild(redoBtn);
        }
    } catch (e) {}

    // Manual-drawing Undo / Redo snapshot stack (never touches auto-strategy lines)
    const undoStack = [];
    const redoStack = [];

    function serializeDrawing(d) {
        return {
            type: d._type,
            points: (d.points || []).map(p => (p ? { time: p.time, logical: p.logical, price: p.price } : null)),
            options: Object.assign({}, d._options || {}),
        };
    }

    function captureManualSnapshot() {
        const all = handler.toolBox?._drawingTool?.drawings || [];
        return JSON.stringify(all.filter(d => !(d._options && d._options.strategy)).map(serializeDrawing));
    }

    function recordUndoSnapshot() {
        try {
            const snap = captureManualSnapshot();
            if (undoStack.length === 0 || undoStack[undoStack.length - 1] !== snap) {
                undoStack.push(snap);
                if (undoStack.length > 30) undoStack.shift();
                redoStack.length = 0;
            }
        } catch (e) {}
    }

    function restoreManualSnapshot(snapJson) {
        try {
            const manual = JSON.parse(snapJson || '[]');
            const all = handler.toolBox?._drawingTool?.drawings || [];
            const stratOnly = all.filter(d => (d._options && d._options.strategy)).map(serializeDrawing);
            const combined = manual.concat(stratOnly);
            handler.toolBox.clearDrawings();
            if (combined.length > 0) {
                handler.toolBox.loadDrawings(combined);
                try { handler.toolBox._drawingTool.repositionOnTime(); } catch (e) {}
            }
            hideFloatBar();
            renderLabels();
            handler.toolBox.saveDrawings();
        } catch (e) {}
    }

    handler.__nseUndoDrawing = function() {
        if (undoStack.length === 0) return;
        const cur = captureManualSnapshot();
        if (undoStack[undoStack.length - 1] === cur && undoStack.length > 1) {
            redoStack.push(undoStack.pop());
        } else if (undoStack[undoStack.length - 1] !== cur) {
            redoStack.push(cur);
        } else {
            return;
        }
        const prev = undoStack[undoStack.length - 1];
        if (prev != null) restoreManualSnapshot(prev);
    };

    handler.__nseRedoDrawing = function() {
        if (redoStack.length === 0) return;
        const next = redoStack.pop();
        undoStack.push(next);
        restoreManualSnapshot(next);
    };
    setTimeout(recordUndoSnapshot, 250);

    // OHLC Weak-Magnet Snapper (like TradingView's Weak Magnet)
    function snapParamToOHLC(param) {
        if (!magnetOn || !param || !param.point || !handler.series) return param;
        try {
            const sd = param.seriesData ? param.seriesData.get(handler.series) : null;
            if (!sd || sd.high == null || sd.low == null) return param;
            const candidates = [sd.high, sd.low, sd.close, sd.open].filter(v => v != null && isFinite(v));
            let bestY = null;
            let bestDist = 18; // 18px magnetic capture radius (weak magnet — freehand outside 18px)
            for (const px of candidates) {
                const y = handler.series.priceToCoordinate(px);
                if (y == null) continue;
                const d = Math.abs(y - param.point.y);
                if (d < bestDist) {
                    bestDist = d;
                    bestY = y;
                }
            }
            if (bestY != null) {
                return Object.assign({}, param, {
                    point: { x: param.point.x, y: bestY }
                });
            }
        } catch (e) {}
        return param;
    }

    // Patch DrawingTool so new drawings get crisp 2px TradingView strokes + Magnet snap + Floating Bar
    try {
        const dt = handler.toolBox._drawingTool;
        if (dt && !dt.__nsePatched) {
            dt.__nsePatched = true;
            const origClick = dt._onClick.bind(dt);
            const origMove = dt._onMouseMove.bind(dt);

            dt._onClick = function(param) {
                const wasDrawing = dt._isDrawing;
                const hadActive = !!dt._activeDrawing;
                const snapped = wasDrawing ? snapParamToOHLC(param) : param;
                origClick(snapped);

                // First click: immediately replace ugly 4px library default with crisp TradingView style
                if (wasDrawing && !hadActive && dt._activeDrawing) {
                    try {
                        dt._activeDrawing.applyOptions(getCleanDrawOpts(dt._activeDrawing._type));
                    } catch (e) {}
                }
                // Second click (or HorizontalLine single click): finished drawing -> select & show floating bar
                if (wasDrawing && !dt._isDrawing && dt.drawings.length > 0) {
                    const newest = dt.drawings[dt.drawings.length - 1];
                    try {
                        newest.applyOptions(getCleanDrawOpts(newest._type));
                        handler.toolBox.saveDrawings();
                        recordUndoSnapshot();
                        selectDrawing(newest);
                    } catch (e) {}
                }
            };

            dt._onMouseMove = function(param) {
                const snapped = (dt._isDrawing && dt._activeDrawing) ? snapParamToOHLC(param) : param;
                origMove(snapped);
            };
        }
    } catch (e) {}

    // ------------------------------------------------------------------
    // 1. Sleek Non-Overlapping On-Chart Label Overlay
    // ------------------------------------------------------------------
    const labelLayer = document.createElement('div');
    labelLayer.style.cssText = (
        'position:absolute;inset:0;pointer-events:none;overflow:hidden;z-index:1500;'
    );
    handler.div.appendChild(labelLayer);

    function pointToXY(pt) {
        if (!pt) return { x: null, y: null };
        const ts = handler.chart.timeScale();
        let x = null;
        if (pt.time != null) x = ts.timeToCoordinate(pt.time);
        if (x == null && pt.logical != null) x = ts.logicalToCoordinate(pt.logical);
        const y = pt.price != null ? handler.series.priceToCoordinate(pt.price) : null;
        return { x, y };
    }

    let lastLabelSig = '';
    let rafPending = false;

    function renderLabels() {
        rafPending = false;
        try {
            const drawings = handler.toolBox?._drawingTool?.drawings || [];
            const w = handler.div.clientWidth || 600;
            const h = handler.div.clientHeight || 400;
            const items = [];

            for (const d of drawings) {
                const txt = (d._options && d._options.text) ? String(d._options.text).trim() : '';
                if (!txt) continue;

                const isStrat = !!(d._options && d._options.strategy);
                let x = null, y = null, alignRight = false;
                if (d._type === 'HorizontalLine') {
                    const p = pointToXY(d.points[0]);
                    y = p.y;
                    x = Math.max(64, w - 92); // Clean right-aligned TradingView pill near price axis!
                    alignRight = true;
                } else if (d._type === 'RayLine') {
                    const p = pointToXY(d.points[0]);
                    x = p.x != null ? Math.max(54, p.x + 8) : 54;
                    y = p.y;
                } else if (d._type === 'VerticalLine') {
                    const p = pointToXY(d.points[0]);
                    x = p.x != null ? p.x + 6 : null;
                    y = 26;
                } else if (d._type === 'TrendLine') {
                    const p1 = pointToXY(d.points[0]);
                    const p2 = pointToXY(d.points[1]);
                    if (p1.x != null && p2.x != null && p1.y != null && p2.y != null) {
                        x = (p1.x + p2.x) / 2;
                        y = (p1.y + p2.y) / 2 - 12;
                    }
                } else if (d._type === 'Box') {
                    const p1 = pointToXY(d.points[0]);
                    const p2 = pointToXY(d.points[1]);
                    if (p1.x != null && p2.x != null && p1.y != null && p2.y != null) {
                        x = Math.min(p1.x, p2.x) + 8;
                        y = Math.min(p1.y, p2.y) + 6;
                    }
                }

                if (x == null || y == null || isNaN(x) || isNaN(y)) continue;
                if (x < -40 || x > w + 40 || y < -16 || y > h + 16) continue;

                const borderCol = d._options.lineColor || '#2962ff';
                items.push({ txt, rx: Math.round(x), ry: Math.round(y - 10), borderCol, alignRight, isStrat });
            }

            // De-overlap right-aligned horizontal labels vertically
            const rightItems = items.filter(it => it.alignRight).sort((a, b) => a.ry - b.ry);
            for (let i = 1; i < rightItems.length; i++) {
                if (rightItems[i].ry - rightItems[i - 1].ry < 19) {
                    rightItems[i].ry = rightItems[i - 1].ry + 19;
                }
            }

            const sig = items.map(it => `${it.txt}|${it.rx}|${it.ry}|${it.borderCol}|${it.alignRight}`).join(';');
            if (sig === lastLabelSig) return;
            lastLabelSig = sig;

            labelLayer.innerHTML = '';
            if (items.length === 0) return;

            const frag = document.createDocumentFragment();
            for (const it of items) {
                const badge = document.createElement('div');
                badge.textContent = it.txt;
                const posCss = it.alignRight
                    ? `right:72px;top:${it.ry}px;`
                    : `left:${it.rx}px;top:${it.ry}px;`;
                const bg = it.isStrat ? 'rgba(19, 23, 34, 0.78)' : 'rgba(30, 34, 45, 0.92)';
                badge.style.cssText = (
                    `position:absolute;${posCss}` +
                    `background:${bg};color:#d1d4dc;font-size:10.5px;font-weight:600;` +
                    `padding:2px 7px;border-radius:4px;border-left:2.5px solid ${it.borderCol};` +
                    `border-top:1px solid rgba(255,255,255,0.06);border-right:1px solid rgba(255,255,255,0.06);border-bottom:1px solid rgba(255,255,255,0.06);` +
                    `white-space:nowrap;backdrop-filter:blur(4px);letter-spacing:0.15px;`
                );
                frag.appendChild(badge);
            }
            labelLayer.appendChild(frag);
        } catch (e) {}
    }

    function scheduleRenderLabels() {
        if (rafPending) return;
        rafPending = true;
        requestAnimationFrame(renderLabels);
    }

    handler.chart.timeScale().subscribeVisibleLogicalRangeChange(scheduleRenderLabels);
    window.addEventListener('resize', scheduleRenderLabels);
    handler.__nseRenderLabels = function() { lastLabelSig = ''; scheduleRenderLabels(); };
    setInterval(scheduleRenderLabels, 1500);

    // ------------------------------------------------------------------
    // 2. Hit-testing helper to find the hovered / clicked drawing
    // ------------------------------------------------------------------
    function findTargetDrawing(clientX, clientY) {
        const drawings = handler.toolBox?._drawingTool?.drawings || [];
        for (let i = drawings.length - 1; i >= 0; i--) {
            if (drawings[i]._state === 1 || drawings[i]._hovered) {
                return drawings[i];
            }
        }
        const rect = handler.div.getBoundingClientRect();
        const pt = { x: clientX - rect.left, y: clientY - rect.top };
        for (let i = drawings.length - 1; i >= 0; i--) {
            try {
                if (drawings[i]._mouseIsOverDrawing({ point: pt }, 10)) {
                    return drawings[i];
                }
            } catch (e) {}
        }
        return null;
    }

    function rgbToHex(col) {
        if (!col) return '#2962ff';
        if (col.startsWith('#') && col.length === 7) return col;
        const tmp = document.createElement('div');
        tmp.style.color = col;
        document.body.appendChild(tmp);
        const cs = getComputedStyle(tmp).color;
        document.body.removeChild(tmp);
        const m = cs.match(/\d+/g);
        if (!m || m.length < 3) return '#2962ff';
        return '#' + [m[0], m[1], m[2]].map(v => Number(v).toString(16).padStart(2, '0')).join('');
    }

    // ------------------------------------------------------------------
    // 3. TradingView-Style Floating Quick-Style Toolbar (on click/draw)
    // ------------------------------------------------------------------
    const floatBar = document.createElement('div');
    floatBar.style.cssText = (
        'position:absolute;top:10px;left:50%;transform:translateX(-50%);display:none;z-index:16000;' +
        'background:rgba(30,34,45,0.96);border:1px solid #363a45;border-radius:8px;' +
        'box-shadow:0 8px 24px rgba(0,0,0,0.55);padding:4px 8px;gap:6px;align-items:center;' +
        'font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;font-size:11px;color:#d1d4dc;' +
        'backdrop-filter:blur(8px);user-select:none;'
    );
    handler.div.appendChild(floatBar);

    let selectedDrawing = null;

    function applyToDrawing(drawing, patch, rememberPref = true) {
        if (!drawing) return;
        if (drawing._options && drawing._options.strategy) {
            delete drawing._options.strategy;
        }
        if (drawing._type === 'Box' && patch.lineColor && !patch.fillColor) {
            patch = Object.assign({}, patch, { fillColor: hexToRgba(patch.lineColor, 0.14) });
        }
        drawing.applyOptions(patch);
        if (rememberPref) savePrefs(patch);
        renderLabels();
        handler.toolBox.saveDrawings();
    }

    function hideFloatBar() {
        floatBar.style.display = 'none';
        selectedDrawing = null;
    }

    function renderFloatBar() {
        if (!selectedDrawing) {
            floatBar.style.display = 'none';
            return;
        }
        const d = selectedDrawing;
        const opts = d._options || {};
        const curColor = rgbToHex(opts.lineColor || '#2962ff');
        const curWidth = Number(opts.width || 2);
        const curStyle = Number(opts.lineStyle || 0);

        floatBar.innerHTML = '';
        floatBar.style.display = 'flex';

        // Type badge
        const tag = document.createElement('span');
        tag.textContent = d._type.replace('Line', '');
        tag.style.cssText = 'color:#787b86;font-weight:600;font-size:10px;text-transform:uppercase;padding-right:4px;border-right:1px solid #2a2e39;';
        floatBar.appendChild(tag);

        // Color swatches (compact TradingView row)
        const swWrap = document.createElement('div');
        swWrap.style.cssText = 'display:flex;gap:3px;align-items:center;padding-right:4px;border-right:1px solid #2a2e39;';
        ['#2962ff', '#089981', '#f23645', '#f59e0b', '#ab47bc', '#26c6da', '#e2e8f0'].forEach(c => {
            const dot = document.createElement('button');
            dot.title = c;
            const active = c.toLowerCase() === curColor.toLowerCase();
            dot.style.cssText = (
                `width:14px;height:14px;border-radius:50%;cursor:pointer;background:${c};padding:0;` +
                `border:${active ? '2px solid #ffffff' : '1px solid rgba(255,255,255,0.18)'};`
            );
            dot.onclick = (ev) => {
                ev.stopPropagation();
                applyToDrawing(d, { lineColor: c });
                renderFloatBar();
            };
            swWrap.appendChild(dot);
        });
        floatBar.appendChild(swWrap);

        // Width quick buttons (1-4px)
        const wWrap = document.createElement('div');
        wWrap.style.cssText = 'display:flex;gap:2px;padding-right:4px;border-right:1px solid #2a2e39;';
        [1, 2, 3, 4].forEach(w => {
            const b = document.createElement('button');
            b.textContent = w + 'px';
            const active = w === curWidth;
            b.style.cssText = (
                `padding:2px 5px;border-radius:4px;cursor:pointer;font-size:10.5px;font-weight:600;border:none;` +
                `background:${active ? '#2962ff' : 'transparent'};color:${active ? '#fff' : '#b2b5be'};`
            );
            b.onclick = (ev) => {
                ev.stopPropagation();
                applyToDrawing(d, { width: w });
                renderFloatBar();
            };
            wWrap.appendChild(b);
        });
        floatBar.appendChild(wWrap);

        // Line style quick buttons
        const sWrap = document.createElement('div');
        sWrap.style.cssText = 'display:flex;gap:2px;padding-right:4px;border-right:1px solid #2a2e39;';
        STYLES.slice(0, 3).forEach(st => {
            const b = document.createElement('button');
            b.textContent = st.short;
            b.title = st.label;
            const active = st.val === curStyle;
            b.style.cssText = (
                `padding:2px 6px;border-radius:4px;cursor:pointer;font-size:10.5px;font-weight:700;border:none;` +
                `background:${active ? '#2962ff' : 'transparent'};color:${active ? '#fff' : '#b2b5be'};`
            );
            b.onclick = (ev) => {
                ev.stopPropagation();
                applyToDrawing(d, { lineStyle: st.val });
                renderFloatBar();
            };
            sWrap.appendChild(b);
        });
        floatBar.appendChild(sWrap);

        // Settings / Label button
        const cfgBtn = document.createElement('button');
        cfgBtn.textContent = 'Aa';
        cfgBtn.title = 'Edit Label & All Properties';
        cfgBtn.style.cssText = 'padding:2px 7px;border-radius:4px;cursor:pointer;border:none;background:transparent;color:#d1d4dc;font-weight:700;';
        cfgBtn.onclick = (ev) => {
            ev.stopPropagation();
            const r = floatBar.getBoundingClientRect();
            openModal(d, r.left, r.bottom + 6);
        };
        floatBar.appendChild(cfgBtn);

        // Delete button
        const delBtn = document.createElement('button');
        delBtn.textContent = '🗑';
        delBtn.title = 'Delete Drawing (Del)';
        delBtn.style.cssText = 'padding:2px 6px;border-radius:4px;cursor:pointer;border:none;background:transparent;color:#f23645;font-size:12px;';
        delBtn.onclick = (ev) => {
            ev.stopPropagation();
            handler.toolBox._drawingTool.delete(d);
            hideFloatBar();
            renderLabels();
            handler.toolBox.saveDrawings();
        };
        floatBar.appendChild(delBtn);
    }

    function selectDrawing(drawing) {
        if (!drawing) {
            hideFloatBar();
            return;
        }
        selectedDrawing = drawing;
        renderFloatBar();
    }

    // ------------------------------------------------------------------
    // 4. Full TradingView Properties Modal (Name, Color, Thickness, Style)
    // ------------------------------------------------------------------
    const modal = document.createElement('div');
    modal.style.cssText = (
        'position:fixed;display:none;z-index:20000;width:276px;' +
        'background:#1e222d;border:1px solid #363a45;border-radius:8px;' +
        'box-shadow:0 14px 36px rgba(0,0,0,0.7);padding:13px;color:#d1d4dc;' +
        'font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;font-size:12px;'
    );
    document.body.appendChild(modal);

    let activeDrawing = null;

    function closeModal() {
        modal.style.display = 'none';
        window.textBoxFocused = false;
        activeDrawing = null;
    }

    function applyEdit(patch) {
        applyToDrawing(activeDrawing, patch, true);
        if (selectedDrawing === activeDrawing) renderFloatBar();
    }

    function openModal(drawing, clientX, clientY) {
        activeDrawing = drawing;
        const opts = drawing._options || {};
        const curName = opts.text || '';
        const curColor = rgbToHex(opts.lineColor || '#2962ff');
        const curWidth = Number(opts.width || 2);
        const curStyle = Number(opts.lineStyle || 0);

        modal.innerHTML = '';

        const hdr = document.createElement('div');
        hdr.style.cssText = 'display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;border-bottom:1px solid #2a2e39;padding-bottom:7px;';
        hdr.innerHTML = `<span style="font-weight:700;color:#f8fafc;">${drawing._type} Settings</span>`;
        const closeBtn = document.createElement('button');
        closeBtn.textContent = '✕';
        closeBtn.style.cssText = 'background:none;border:none;color:#787b86;cursor:pointer;font-size:14px;';
        closeBtn.onclick = closeModal;
        hdr.appendChild(closeBtn);
        modal.appendChild(hdr);

        const nameLbl = document.createElement('div');
        nameLbl.textContent = 'Text Label';
        nameLbl.style.cssText = 'color:#787b86;margin-bottom:4px;font-size:11px;font-weight:600;';
        modal.appendChild(nameLbl);

        const nameInput = document.createElement('input');
        nameInput.type = 'text';
        nameInput.value = curName;
        nameInput.placeholder = 'e.g. Weekly Support, BOS, Entry...';
        nameInput.style.cssText = (
            'width:100%;box-sizing:border-box;padding:6px 9px;margin-bottom:11px;' +
            'background:#131722;border:1px solid #363a45;border-radius:6px;color:#f8fafc;outline:none;'
        );
        nameInput.addEventListener('focus', () => { window.textBoxFocused = true; nameInput.style.borderColor = '#2962ff'; });
        nameInput.addEventListener('blur', () => { window.textBoxFocused = false; nameInput.style.borderColor = '#363a45'; });
        nameInput.addEventListener('input', () => { applyEdit({ text: nameInput.value }); });
        nameInput.addEventListener('keydown', (e) => {
            e.stopPropagation();
            if (e.key === 'Enter' || e.key === 'Escape') closeModal();
        });
        modal.appendChild(nameInput);

        const colLbl = document.createElement('div');
        colLbl.textContent = 'Color';
        colLbl.style.cssText = 'color:#787b86;margin-bottom:5px;font-size:11px;font-weight:600;';
        modal.appendChild(colLbl);

        const swatchRow = document.createElement('div');
        swatchRow.style.cssText = 'display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px;align-items:center;';
        COLORS.forEach(c => {
            const sw = document.createElement('div');
            sw.style.cssText = (
                `width:18px;height:18px;border-radius:4px;cursor:pointer;background:${c};` +
                `border:${c.toLowerCase() === curColor.toLowerCase() ? '2px solid #fff' : '1px solid #363a45'};`
            );
            sw.onclick = () => {
                colorPicker.value = c;
                applyEdit({ lineColor: c });
                openModal(drawing, clientX, clientY);
            };
            swatchRow.appendChild(sw);
        });
        const colorPicker = document.createElement('input');
        colorPicker.type = 'color';
        colorPicker.value = curColor;
        colorPicker.title = 'Custom color';
        colorPicker.style.cssText = 'width:24px;height:20px;border:none;background:none;cursor:pointer;padding:0;';
        colorPicker.oninput = () => applyEdit({ lineColor: colorPicker.value });
        swatchRow.appendChild(colorPicker);
        modal.appendChild(swatchRow);

        const wLbl = document.createElement('div');
        wLbl.textContent = 'Stroke Width';
        wLbl.style.cssText = 'color:#787b86;margin-bottom:5px;font-size:11px;font-weight:600;';
        modal.appendChild(wLbl);

        const wRow = document.createElement('div');
        wRow.style.cssText = 'display:flex;gap:5px;margin-bottom:11px;';
        [1, 2, 3, 4, 5].forEach(w => {
            const btn = document.createElement('button');
            btn.textContent = w + 'px';
            const active = w === curWidth;
            btn.style.cssText = (
                `flex:1;padding:5px 0;border-radius:5px;cursor:pointer;font-size:11px;font-weight:600;` +
                `background:${active ? '#2962ff' : '#131722'};color:${active ? '#fff' : '#b2b5be'};` +
                `border:1px solid ${active ? '#2962ff' : '#363a45'};`
            );
            btn.onclick = () => {
                applyEdit({ width: w });
                openModal(drawing, clientX, clientY);
            };
            wRow.appendChild(btn);
        });
        modal.appendChild(wRow);

        const sLbl = document.createElement('div');
        sLbl.textContent = 'Line Style';
        sLbl.style.cssText = 'color:#787b86;margin-bottom:5px;font-size:11px;font-weight:600;';
        modal.appendChild(sLbl);

        const sRow = document.createElement('div');
        sRow.style.cssText = 'display:flex;gap:4px;margin-bottom:12px;';
        STYLES.forEach(st => {
            const btn = document.createElement('button');
            btn.textContent = st.label;
            const active = st.val === curStyle;
            btn.style.cssText = (
                `flex:1;padding:5px 2px;border-radius:5px;cursor:pointer;font-size:11px;` +
                `background:${active ? '#2962ff' : '#131722'};color:${active ? '#fff' : '#b2b5be'};` +
                `border:1px solid ${active ? '#2962ff' : '#363a45'};`
            );
            btn.onclick = () => {
                applyEdit({ lineStyle: st.val });
                openModal(drawing, clientX, clientY);
            };
            sRow.appendChild(btn);
        });
        modal.appendChild(sRow);

        const ftr = document.createElement('div');
        ftr.style.cssText = 'display:flex;justify-content:space-between;gap:8px;border-top:1px solid #2a2e39;padding-top:9px;';

        const delBtn = document.createElement('button');
        delBtn.textContent = 'Delete';
        delBtn.style.cssText = 'padding:5px 12px;border-radius:5px;border:none;background:#f23645;color:#fff;cursor:pointer;font-weight:600;';
        delBtn.onclick = () => {
            handler.toolBox._drawingTool.delete(drawing);
            closeModal();
            hideFloatBar();
            renderLabels();
            handler.toolBox.saveDrawings();
        };

        const doneBtn = document.createElement('button');
        doneBtn.textContent = 'Done';
        doneBtn.style.cssText = 'padding:5px 14px;border-radius:5px;border:none;background:#2962ff;color:#fff;cursor:pointer;font-weight:600;';
        doneBtn.onclick = closeModal;

        ftr.appendChild(delBtn);
        ftr.appendChild(doneBtn);
        modal.appendChild(ftr);

        modal.style.display = 'block';
        const mw = modal.offsetWidth || 276;
        const mh = modal.offsetHeight || 300;
        const left = Math.min(window.innerWidth - mw - 12, Math.max(12, clientX + 8));
        const top = Math.min(window.innerHeight - mh - 12, Math.max(12, clientY + 8));
        modal.style.left = left + 'px';
        modal.style.top = top + 'px';

        setTimeout(() => nameInput.focus(), 10);
    }

    // Single-click on a drawing selects it & shows the TradingView floating toolbar
    handler.div.addEventListener('mousedown', (ev) => {
        if (floatBar.contains(ev.target) || modal.contains(ev.target)) return;
        if (ev.button !== 0) return;
        if (handler.toolBox?._drawingTool?._isDrawing) return;
        const target = findTargetDrawing(ev.clientX, ev.clientY);
        if (target && !(target._options && target._options.strategy)) {
            selectDrawing(target);
        } else if (!target) {
            hideFloatBar();
        }
    });

    handler.div.addEventListener('contextmenu', (ev) => {
        const target = findTargetDrawing(ev.clientX, ev.clientY);
        if (!target) return;
        ev.preventDefault();
        ev.stopPropagation();
        selectDrawing(target);
        openModal(target, ev.clientX, ev.clientY);
    }, true);

    handler.div.addEventListener('dblclick', (ev) => {
        const target = findTargetDrawing(ev.clientX, ev.clientY);
        if (!target) return;
        ev.preventDefault();
        ev.stopPropagation();
        selectDrawing(target);
        openModal(target, ev.clientX, ev.clientY);
    }, true);

    document.addEventListener('mousedown', (ev) => {
        if (modal.style.display === 'block' && !modal.contains(ev.target)) {
            closeModal();
        }
    });

    handler.wrapper.addEventListener('mouseup', () => {
        setTimeout(() => {
            try {
                if (handler.toolBox && !handler.toolBox._drawingTool._isDrawing) {
                    renderLabels();
                    handler.toolBox.saveDrawings();
                }
            } catch (e) {}
        }, 80);
    });

    // Keyboard shortcuts: Delete/Backspace deletes selected drawing, M toggles Magnet, Esc closes bar
    document.addEventListener('keydown', (ev) => {
        if (window.textBoxFocused) return;
        if ((ev.ctrlKey || ev.metaKey) && ev.code === 'KeyZ' && !ev.shiftKey) {
            ev.preventDefault();
            if (handler.__nseUndoDrawing) handler.__nseUndoDrawing();
        } else if ((ev.ctrlKey || ev.metaKey) && (ev.code === 'KeyY' || (ev.shiftKey && ev.code === 'KeyZ'))) {
            ev.preventDefault();
            if (handler.__nseRedoDrawing) handler.__nseRedoDrawing();
        } else if ((ev.key === 'Delete' || ev.key === 'Backspace') && selectedDrawing) {
            ev.preventDefault();
            handler.toolBox._drawingTool.delete(selectedDrawing);
            hideFloatBar();
            renderLabels();
            handler.toolBox.saveDrawings();
            recordUndoSnapshot();
        } else if (ev.key === 'Escape') {
            closeModal();
            hideFloatBar();
            try {
                const dt = handler.toolBox?._drawingTool;
                if (dt) {
                    dt._isDrawing = false;
                    dt._activeDrawing = null;
                    if (dt.stopDrawing) dt.stopDrawing();
                }
            } catch (e) {}
        } else if ((ev.key === 'm' || ev.key === 'M') && !ev.ctrlKey && !ev.altKey && !ev.metaKey) {
            if (handler.__nseToggleMagnet) handler.__nseToggleMagnet();
        }
    });
})
"""


class DrawingStore:
    """
    Manages automatic persistence of lightweight-charts toolbox drawings in `drawings.json`
    and installs the TradingView-style properties editor (color, thickness, style, label).
    """

    def __init__(self, file_path: Path | str = DEFAULT_DRAWINGS_PATH) -> None:
        self.file_path = Path(file_path)
        self._data: Dict[str, List[Dict[str, Any]]] = {}
        self.hidden: bool = False
        self.load_from_disk()

    # ------------------------------------------------------------------
    # Disk I/O (atomic persistence)
    # ------------------------------------------------------------------
    def load_from_disk(self) -> Dict[str, List[Dict[str, Any]]]:
        if not self.file_path.exists():
            self._data = {}
            return self._data
        try:
            with self.file_path.open("r", encoding="utf-8") as fh:
                raw = json.load(fh)
            if isinstance(raw, dict):
                self._data = {str(k): v for k, v in raw.items() if isinstance(v, list)}
            else:
                self._data = {}
        except Exception as exc:
            logger.error("Failed to read %s: %s", self.file_path, exc)
            self._data = {}
        return self._data

    def save_to_disk(self) -> None:
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.file_path.with_suffix(".json.tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            json.dump(self._data, fh, indent=2)
        os.replace(tmp_path, self.file_path)

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------
    def get(self, tag: str) -> List[Dict[str, Any]]:
        return list(self._data.get(tag, []))

    def count(self, tag: str) -> int:
        return len(self._data.get(tag, []))

    def set_drawings(self, tag: str, drawings: List[Dict[str, Any]]) -> None:
        self._data[tag] = list(drawings)
        self.save_to_disk()

    def clear_tag(self, tag: str) -> None:
        self._data[tag] = []
        self.save_to_disk()

    # ------------------------------------------------------------------
    # lightweight-charts ToolBox integration
    # ------------------------------------------------------------------
    def bind_chart(
        self,
        chart: Any,
        get_tag: Callable[[], str],
        on_change: Optional[Callable[[str, int], None]] = None,
    ) -> None:
        toolbox = getattr(chart, "toolbox", None)
        if toolbox is None:
            raise ValueError("Chart must be initialized with toolbox=True before binding DrawingStore.")

        toolbox.drawings = self._data

        def _handle_save(raw_json: str) -> None:
            # Never overwrite persisted drawings when drawings are temporarily hidden
            if self.hidden:
                return
            tag = get_tag()
            if not tag:
                return
            try:
                parsed = json.loads(raw_json) if isinstance(raw_json, str) else raw_json
                if not isinstance(parsed, list):
                    return
            except json.JSONDecodeError as exc:
                logger.warning("Ignoring malformed drawings payload for %s: %s", tag, exc)
                return

            # Only persist manual (non-strategy) drawings so toggling auto-strategy lines
            # never pollutes or deletes the user's saved drawings.
            manual_only = [
                item
                for item in parsed
                if not (isinstance(item, dict) and isinstance(item.get("options"), dict) and item["options"].get("strategy"))
            ]

            self._data[tag] = manual_only
            toolbox.drawings[tag] = manual_only
            try:
                self.save_to_disk()
            except Exception as exc:
                logger.error("Failed saving drawings for %s: %s", tag, exc)
            if on_change is not None:
                on_change(tag, len(manual_only))

        chart.win.handlers[f"save_drawings{toolbox.id}"] = _handle_save

        # Install TradingView-style editor + live labels + drag/undo persistence
        # Leading semicolon prevents ASI concatenation bug after lightweight-charts' syncCharts(...)
        chart.run_script(f";({_TV_DRAWING_ENHANCER_JS})({chart.id});", run_last=True)

    def apply_to_chart(
        self,
        chart: Any,
        tag: str,
        extra_drawings: Optional[List[Dict[str, Any]]] = None,
    ) -> int:
        """
        Clear chart drawings and load persisted manual drawings for `tag`,
        plus optional auto-strategy overlay drawings (unless currently hidden).
        """
        toolbox = getattr(chart, "toolbox", None)
        if toolbox is None:
            return 0

        manual = self._data.get(tag, [])
        if self.hidden:
            chart.run_script(
                f"""
                ;(function() {{
                    try {{
                        if ({chart.id}.toolBox) {{
                            {chart.id}.toolBox.clearDrawings();
                            if ({chart.id}.__nseRenderLabels) {{
                                setTimeout({chart.id}.__nseRenderLabels, 40);
                            }}
                        }}
                    }} catch (e) {{}}
                }})();
                """
            )
            return len(manual)

        combined = list(manual) + list(extra_drawings or [])
        payload = json.dumps(combined)
        chart.run_script(
            f"""
            ;(function() {{
                try {{
                    if ({chart.id}.toolBox) {{
                        {chart.id}.toolBox.clearDrawings();
                        const _items = {payload};
                        if (_items.length > 0) {{
                            {chart.id}.toolBox.loadDrawings(_items);
                            try {{
                                {chart.id}.toolBox._drawingTool.repositionOnTime();
                            }} catch (e) {{}}
                        }}
                        if ({chart.id}.__nseRenderLabels) {{
                            setTimeout({chart.id}.__nseRenderLabels, 60);
                        }}
                    }}
                }} catch (e) {{}}
            }})();
            """
        )
        return len(manual)

    def clear_chart(
        self,
        chart: Any,
        tag: str,
        keep_extra: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Clear manual drawings for `tag` both on-screen and in `drawings.json`."""
        self.clear_tag(tag)
        self.apply_to_chart(chart, tag, extra_drawings=keep_extra)

    # ------------------------------------------------------------------
    # Horizontal-line price alert check
    # ------------------------------------------------------------------
    def check_horizontal_alerts(
        self,
        tag: str,
        df: pd.DataFrame,
        proximity_pct: float = 0.5,
    ) -> List[str]:
        if df is None or df.empty:
            return []

        items = self._data.get(tag, [])
        if not items:
            return []

        last = df.iloc[-1]
        low = float(last["low"])
        high = float(last["high"])
        close = float(last["close"])
        if close <= 0:
            return []

        alerts: List[str] = []
        for item in items:
            if item.get("type") != "HorizontalLine":
                continue
            points = item.get("points") or []
            if not points or not isinstance(points[0], dict):
                continue
            price = points[0].get("price")
            if price is None:
                continue
            level = float(price)
            name = (item.get("options") or {}).get("text") or f"{level:.2f}"
            if low <= level <= high:
                alerts.append(f"HIT {name}")
            elif abs(close - level) / close * 100.0 <= proximity_pct:
                alerts.append(f"NEAR {name}")
        return alerts
