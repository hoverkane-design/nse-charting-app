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
        '#2962ff', '#26a69a', '#ef5350', '#f59e0b',
        '#a855f7', '#38bdf8', '#facc15', '#ec4899',
        '#22c55e', '#f97316', '#e2e8f0', '#94a3b8'
    ];
    const STYLES = [
        { label: 'Solid', val: 0 },
        { label: 'Dotted', val: 1 },
        { label: 'Dashed', val: 2 },
        { label: 'L-Dash', val: 3 }
    ];

    // ------------------------------------------------------------------
    // 1. Live Label Overlay Layer (renders `options.text` on the chart)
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

    function renderLabels() {
        try {
            const drawings = handler.toolBox?._drawingTool?.drawings || [];
            labelLayer.innerHTML = '';
            const w = handler.div.clientWidth || 600;
            const h = handler.div.clientHeight || 400;

            for (const d of drawings) {
                const txt = (d._options && d._options.text) ? String(d._options.text).trim() : '';
                if (!txt) continue;

                let x = null, y = null;
                if (d._type === 'HorizontalLine') {
                    const p = pointToXY(d.points[0]);
                    y = p.y;
                    x = 58; // Clear of left toolbox icons
                } else if (d._type === 'RayLine') {
                    const p = pointToXY(d.points[0]);
                    x = p.x != null ? Math.max(58, p.x + 8) : 58;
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
                        y = (p1.y + p2.y) / 2 - 14;
                    }
                } else if (d._type === 'Box') {
                    const p1 = pointToXY(d.points[0]);
                    const p2 = pointToXY(d.points[1]);
                    if (p1.x != null && p2.x != null && p1.y != null && p2.y != null) {
                        x = Math.min(p1.x, p2.x) + 6;
                        y = Math.min(p1.y, p2.y) + 6;
                    }
                }

                if (x == null || y == null || isNaN(x) || isNaN(y)) continue;
                if (x < -40 || x > w + 40 || y < -20 || y > h + 20) continue;

                const badge = document.createElement('div');
                const borderCol = d._options.lineColor || '#2962ff';
                badge.textContent = txt;
                badge.style.cssText = (
                    `position:absolute;left:${Math.round(x)}px;top:${Math.round(y - 10)}px;` +
                    `background:rgba(13,17,23,0.88);color:#f1f5f9;font-size:11px;font-weight:600;` +
                    `padding:2px 6px;border-radius:4px;border-left:3px solid ${borderCol};` +
                    `white-space:nowrap;box-shadow:0 1px 4px rgba(0,0,0,0.45);`
                );
                labelLayer.appendChild(badge);
            }
        } catch (e) {}
    }

    // Re-render labels on zoom/pan/crosshair/resize
    handler.chart.timeScale().subscribeVisibleLogicalRangeChange(renderLabels);
    handler.chart.subscribeCrosshairMove(renderLabels);
    window.addEventListener('resize', renderLabels);
    handler.__nseRenderLabels = renderLabels;

    // Periodic lightweight sync for initial load / y-axis autoscale changes
    setInterval(renderLabels, 350);

    // ------------------------------------------------------------------
    // 2. Hit-testing helper to find the hovered / clicked drawing
    // ------------------------------------------------------------------
    function findTargetDrawing(clientX, clientY) {
        const drawings = handler.toolBox?._drawingTool?.drawings || [];
        // First check drawings in HOVERING state (_state === 1)
        for (let i = drawings.length - 1; i >= 0; i--) {
            if (drawings[i]._state === 1 || drawings[i]._hovered) {
                return drawings[i];
            }
        }
        // Fallback geometric hit-test against chart container coordinates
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

    // ------------------------------------------------------------------
    // 3. TradingView-style Properties Modal (Name, Color, Thickness, Style)
    // ------------------------------------------------------------------
    const modal = document.createElement('div');
    modal.style.cssText = (
        'position:fixed;display:none;z-index:20000;width:270px;' +
        'background:#161b26;border:1px solid #334155;border-radius:8px;' +
        'box-shadow:0 12px 32px rgba(0,0,0,0.65);padding:12px;color:#e2e8f0;' +
        'font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;font-size:12px;'
    );
    document.body.appendChild(modal);

    let activeDrawing = null;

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

    function closeModal() {
        modal.style.display = 'none';
        window.textBoxFocused = false;
        activeDrawing = null;
    }

    function applyEdit(patch) {
        if (!activeDrawing) return;
        // If user customizes an auto-strategy drawing, promote it to a persistent manual drawing
        if (activeDrawing._options && activeDrawing._options.strategy) {
            delete activeDrawing._options.strategy;
        }
        activeDrawing.applyOptions(patch);
        renderLabels();
        handler.toolBox.saveDrawings();
    }

    function openModal(drawing, clientX, clientY) {
        activeDrawing = drawing;
        const opts = drawing._options || {};
        const curName = opts.text || '';
        const curColor = rgbToHex(opts.lineColor || '#2962ff');
        const curWidth = Number(opts.width || 2);
        const curStyle = Number(opts.lineStyle || 0);
        const isBox = drawing._type === 'Box';

        modal.innerHTML = '';

        // Header
        const hdr = document.createElement('div');
        hdr.style.cssText = 'display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;border-bottom:1px solid #2a3346;padding-bottom:6px;';
        hdr.innerHTML = `<span style="font-weight:700;color:#f8fafc;">${drawing._type} Settings</span>`;
        const closeBtn = document.createElement('button');
        closeBtn.textContent = '✕';
        closeBtn.style.cssText = 'background:none;border:none;color:#94a3b8;cursor:pointer;font-size:14px;';
        closeBtn.onclick = closeModal;
        hdr.appendChild(closeBtn);
        modal.appendChild(hdr);

        // Name / Label input
        const nameLbl = document.createElement('div');
        nameLbl.textContent = 'Name / Label';
        nameLbl.style.cssText = 'color:#94a3b8;margin-bottom:4px;font-size:11px;';
        modal.appendChild(nameLbl);

        const nameInput = document.createElement('input');
        nameInput.type = 'text';
        nameInput.value = curName;
        nameInput.placeholder = 'e.g. Weekly Support, BOS, Entry...';
        nameInput.style.cssText = (
            'width:100%;box-sizing:border-box;padding:6px 8px;margin-bottom:10px;' +
            'background:#0d1117;border:1px solid #334155;border-radius:5px;color:#f8fafc;outline:none;'
        );
        nameInput.addEventListener('focus', () => { window.textBoxFocused = true; });
        nameInput.addEventListener('blur', () => { window.textBoxFocused = false; });
        nameInput.addEventListener('input', () => { applyEdit({ text: nameInput.value }); });
        nameInput.addEventListener('keydown', (e) => {
            e.stopPropagation();
            if (e.key === 'Enter' || e.key === 'Escape') closeModal();
        });
        modal.appendChild(nameInput);

        // Color swatches + custom color picker
        const colLbl = document.createElement('div');
        colLbl.textContent = 'Line Color';
        colLbl.style.cssText = 'color:#94a3b8;margin-bottom:4px;font-size:11px;';
        modal.appendChild(colLbl);

        const swatchRow = document.createElement('div');
        swatchRow.style.cssText = 'display:flex;flex-wrap:wrap;gap:5px;margin-bottom:8px;align-items:center;';
        COLORS.forEach(c => {
            const sw = document.createElement('div');
            sw.style.cssText = (
                `width:18px;height:18px;border-radius:4px;cursor:pointer;background:${c};` +
                `border:${c.toLowerCase() === curColor.toLowerCase() ? '2px solid #fff' : '1px solid #334155'};`
            );
            sw.onclick = () => {
                colorPicker.value = c;
                applyEdit({ lineColor: c });
                if (isBox) {
                    const hex = c.replace('#', '');
                    const r = parseInt(hex.slice(0,2),16), g = parseInt(hex.slice(2,4),16), b = parseInt(hex.slice(4,6),16);
                    applyEdit({ fillColor: `rgba(${r}, ${g}, ${b}, 0.22)` });
                }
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

        // Thickness selector (1px - 5px)
        const wLbl = document.createElement('div');
        wLbl.textContent = 'Thickness';
        wLbl.style.cssText = 'color:#94a3b8;margin-bottom:4px;font-size:11px;';
        modal.appendChild(wLbl);

        const wRow = document.createElement('div');
        wRow.style.cssText = 'display:flex;gap:5px;margin-bottom:10px;';
        [1, 2, 3, 4, 5].forEach(w => {
            const btn = document.createElement('button');
            btn.textContent = w + 'px';
            const active = w === curWidth;
            btn.style.cssText = (
                `flex:1;padding:4px 0;border-radius:4px;cursor:pointer;font-size:11px;font-weight:600;` +
                `background:${active ? '#2962ff' : '#0d1117'};color:${active ? '#fff' : '#cbd5e1'};` +
                `border:1px solid ${active ? '#2962ff' : '#334155'};`
            );
            btn.onclick = () => {
                applyEdit({ width: w });
                openModal(drawing, clientX, clientY);
            };
            wRow.appendChild(btn);
        });
        modal.appendChild(wRow);

        // Line Style selector
        const sLbl = document.createElement('div');
        sLbl.textContent = 'Line Style';
        sLbl.style.cssText = 'color:#94a3b8;margin-bottom:4px;font-size:11px;';
        modal.appendChild(sLbl);

        const sRow = document.createElement('div');
        sRow.style.cssText = 'display:flex;gap:4px;margin-bottom:12px;';
        STYLES.forEach(st => {
            const btn = document.createElement('button');
            btn.textContent = st.label;
            const active = st.val === curStyle;
            btn.style.cssText = (
                `flex:1;padding:4px 2px;border-radius:4px;cursor:pointer;font-size:11px;` +
                `background:${active ? '#2962ff' : '#0d1117'};color:${active ? '#fff' : '#cbd5e1'};` +
                `border:1px solid ${active ? '#2962ff' : '#334155'};`
            );
            btn.onclick = () => {
                applyEdit({ lineStyle: st.val });
                openModal(drawing, clientX, clientY);
            };
            sRow.appendChild(btn);
        });
        modal.appendChild(sRow);

        // Footer actions: Delete + Done
        const ftr = document.createElement('div');
        ftr.style.cssText = 'display:flex;justify-content:space-between;gap:8px;border-top:1px solid #2a3346;padding-top:8px;';

        const delBtn = document.createElement('button');
        delBtn.textContent = 'Delete';
        delBtn.style.cssText = 'padding:5px 12px;border-radius:5px;border:none;background:#dc2626;color:#fff;cursor:pointer;font-weight:600;';
        delBtn.onclick = () => {
            handler.toolBox._drawingTool.delete(drawing);
            closeModal();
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

        // Position safely inside viewport
        modal.style.display = 'block';
        const mw = modal.offsetWidth || 270;
        const mh = modal.offsetHeight || 290;
        const left = Math.min(window.innerWidth - mw - 12, Math.max(12, clientX + 8));
        const top = Math.min(window.innerHeight - mh - 12, Math.max(12, clientY + 8));
        modal.style.left = left + 'px';
        modal.style.top = top + 'px';

        setTimeout(() => nameInput.focus(), 10);
    }

    // Intercept right-click & double-click on drawings in capture phase
    handler.div.addEventListener('contextmenu', (ev) => {
        const target = findTargetDrawing(ev.clientX, ev.clientY);
        if (!target) return;
        ev.preventDefault();
        ev.stopPropagation();
        openModal(target, ev.clientX, ev.clientY);
    }, true);

    handler.div.addEventListener('dblclick', (ev) => {
        const target = findTargetDrawing(ev.clientX, ev.clientY);
        if (!target) return;
        ev.preventDefault();
        ev.stopPropagation();
        openModal(target, ev.clientX, ev.clientY);
    }, true);

    document.addEventListener('mousedown', (ev) => {
        if (modal.style.display === 'block' && !modal.contains(ev.target)) {
            closeModal();
        }
    });

    // Persist after dragging an existing drawing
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

    // Persist after Ctrl+Z / Cmd+Z undo
    document.addEventListener('keydown', (ev) => {
        if ((ev.ctrlKey || ev.metaKey) && ev.code === 'KeyZ' && !window.textBoxFocused) {
            setTimeout(() => {
                try {
                    if (handler.toolBox) {
                        renderLabels();
                        handler.toolBox.saveDrawings();
                    }
                } catch (e) {}
            }, 80);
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
            self.save_to_disk()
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
                if ({chart.id}.toolBox) {{
                    {chart.id}.toolBox.clearDrawings();
                    if ({chart.id}.__nseRenderLabels) {{
                        setTimeout({chart.id}.__nseRenderLabels, 40);
                    }}
                }}
                """
            )
            return len(manual)

        combined = list(manual) + list(extra_drawings or [])
        payload = json.dumps(combined)
        chart.run_script(
            f"""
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
