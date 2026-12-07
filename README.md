# NSE Pro Desktop Charting Terminal

A local Python desktop charting application for Nairobi Securities Exchange (`NSEKE`) equities built with `lightweight-charts-python`, `tvdatafeed-enhanced`, `pandas`, and SQLite — removing TradingView free-tier limits and integrating your Top-Down Nested-Fractal Market Structure strategy.

## Features
- **Complete NSE Universe (69 Tickers) & Deep SQLite Cache (`nse_data.db`)**: Full NSE watchlist with ~2,500–5,000 bars across **`1W`, `1D`, `4H`, `2H`, `1H`** and transparent symbol aliases (e.g., `HFCK → HFCB`, `WTKL → WTK`).
- **Candles / Line Chart Mode (`Alt+L`)**: Switch instantly between Candlesticks and a clean Close-Price Line chart to inspect pure internal price-action structure (`HH / HL / LH / LL`) without wick noise.
- **TradingView-Style Drawing Editor & Hide Toggle (`drawings.json`)**:
  - Built-in interactive toolbox (TrendLine, HorizontalLine, RayLine, Box/Zone, VerticalLine — unlimited drawings)
  - **Right-click or double-click any drawing** to edit **Name/Label** (rendered live on chart), **Color**, **Thickness (`1px–5px`)**, **Line Style**, or **Delete**
  - **`Hide / Show` (`Alt+H`)**: Temporarily hide all manual & auto drawings without touching `drawings.json`
- **Top-Down Market Structure Strategy (`strategy.py`)**:
  - **`Auto: ON/OFF`**: Automatically draws `HH/HL/LH/LL` swing legs, protected Invalidation & BOS horizontal lines, and Pullback Break trendlines
  - **`Strategy` (`Alt+S`)**: Floating 5-timeframe (`1W → 1D → 4H → 2H → 1H`) Top-Down modal with nested pairwise readings and weighted Bias
  - **Strict `> 5.0` NSE Screener Signal**: Displays **`BUY`** only when the weighted Top-Down score is strictly **`> +5.0`** and **`SELL`** only when **`< -5.0`** (actionable setups automatically sort to the top)
- **Reset Chart View (`Reset` / `Alt+0`)**: Resets zoom, time scale, and price auto-scale across all panes.
- **Historical Bar Replay**, **Price-Level Alerts**, and **CSV Export**.

## Launch

```powershell
cd C:\users\alex\nse-charting-app
.\.venv\Scripts\python.exe app.py
```

## Shortcuts
- **Type any NSE ticker** + `Enter`: Jump straight to that chart
- `Alt+1` .. `Alt+5`: Switch timeframe (`1W`, `1D`, `4H`, `2H`, `1H`)
- `Alt+L`: Toggle **Line / Candles** chart mode
- `Alt+H`: Toggle **Hide / Show** drawings
- `Alt+0`: **Reset** chart zoom & price auto-scale
- `Alt+S`: Open **Top-Down Strategy** modal
- `Alt+R`: Force refresh current ticker from TradingView
- `Alt+N`: Step forward 1 bar in Replay mode
- `Ctrl+Z`: Undo last drawing (auto-saved)
- **Right-click or double-click** any drawing: Edit Name, Color, Thickness, Style, or Delete
