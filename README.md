# NSE Pro Desktop Charting Terminal

A local Python desktop charting application for Nairobi Securities Exchange (`NSEKE`) equities built with `lightweight-charts-python`, `tvdatafeed-enhanced`, `pandas`, and SQLite — removing TradingView free-tier limits and integrating your Top-Down Nested-Fractal Market Structure strategy.

## Features
- **Deep Local SQLite Cache (`nse_data.db`)**: Fetches up to **~2,500–5,000 bars** per timeframe across **`1W`, `1D`, `4H`, `2H`, `1H`** with automatic backfill & incremental updates.
- **TradingView-Style Drawing Editor (`drawings.json`)**:
  - Built-in interactive toolbox (TrendLine, HorizontalLine, RayLine, Box/Zone, VerticalLine — no 30-drawing limit)
  - **Right-click or double-click any drawing** to change its **Name/Label** (rendered live on the chart), **Color** (12 swatches + custom picker), **Thickness** (`1px–5px`), **Line Style**, or **Delete**
  - Automatically saved per ticker in `drawings.json` and restored on ticker switch or restart
- **Top-Down Market Structure Strategy (`strategy.py`)**:
  - **`Auto Lines: ON/OFF`**: Automatically detects `HH/HL/LH/LL` swing pivots and draws structure legs, protected Invalidation & BOS horizontal levels, and Pullback Break trendlines directly on both Main and MTF charts
  - **`Strategy` (`Alt+S`)**: Runs the full 5-timeframe (`1W → 1D → 4H → 2H → 1H`) nested-fractal interpretation table, pairwise readings, and weighted Bias (`BUY / SELL / NEUTRAL`) inside a floating modal
- **Synchronized 4-Pane Pro Layout**:
  - **Main Chart** (left-top) + **Paired MTF Chart** (right-top) + **Oscillator Sub-Pane** (`RSI / MACD / ATR`, left-bottom) + **Clickable NSE Screener** (right-bottom)
- **Historical Bar Replay** (`Replay` + `Step >`), **Price-Level Alerts** on HorizontalLines, and **CSV Export**.

## Launch

```powershell
cd C:\users\alex\nse-charting-app
.\.venv\Scripts\python.exe app.py
```

## Shortcuts
- **Type any NSE ticker** (e.g., `SCOM`, `CARB`, `IMH`, `HFCK`, `BRIT`, `EQTY`, `KCB`, `EABL`) + `Enter`: Jump straight to that chart
- `Alt+1` .. `Alt+5`: Switch timeframe (`1W`, `1D`, `4H`, `2H`, `1H`)
- `Alt+S`: Open Top-Down Strategy Report modal
- `Alt+R`: Force refresh current ticker from TradingView
- `Alt+N`: Step forward 1 bar in Replay mode
- `Ctrl+Z`: Undo last drawing (auto-saved)
- **Right-click or double-click** any drawing: Edit Name, Color, Thickness (`1px–5px`), Line Style, or Delete
