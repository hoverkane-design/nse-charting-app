# NSE Pro Desktop Charting Terminal

> **A local, zero-cap TradingView replacement purpose-built for the Nairobi Securities Exchange (`NSEKE`)** — featuring unlimited persistent drawings with a TradingView-style property editor, synchronized multi-timeframe charts (`1W`, `1D`, `4H`, `2H`, `1H`), deep local SQLite OHLCV caching (~2,500+ bars across 57 NSE equities), historical Bar Replay, and an integrated **Top-Down Nested-Fractal Market Structure Strategy & Screener**.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776ab?logo=python&logoColor=white)
![UI](https://img.shields.io/badge/Charting-lightweight--charts--python-2962ff)
![Storage](https://img.shields.io/badge/Cache-SQLite%20WAL-003b57?logo=sqlite&logoColor=white)
![Exchange](https://img.shields.io/badge/Exchange-NSEKE%20(57%20Equities)-26a69a)

---

## Why This Exists (vs. TradingView Free Tier)

| Capability | TradingView Free Tier | NSE Pro Desktop Terminal |
| --- | --- | --- |
| **Saved Drawings per Chart** | Capped (30 drawings / limited layouts) | **Unlimited** — atomically persisted per ticker in `drawings.json` |
| **Multi-Timeframe Split View** | Paid tier only | **Built-in 4-Pane Synchronized Layout** (Main + Paired MTF + Oscillator + Screener) |
| **Simultaneous Indicators** | Max 2 indicators | **Unlimited** (EMA 20/50/200, Bollinger Bands, RSI 14, MACD 12/26/9, ATR 14) |
| **Historical Bar Replay** | Paid tier only (intraday gated) | **Free on all 5 timeframes** (`1W`, `1D`, `4H`, `2H`, `1H`) |
| **Drawing Customization** | Color, thickness, style, text | **Right-click / Double-click Editor**: Color, Thickness (`1–5px`), Style, Live On-Chart Name/Label |
| **Strategy Automation** | Manual / Pine limits | **Auto-Draws `HH/HL/LH/LL` Structure Legs, BOS/Invalidation Lines & Pullback Break Trendlines** |
| **NSE Market Screener** | Limited / delayed | **Local 57-Ticker NSEKE Screener** with strict `|score| > 5.0` Top-Down `BUY`/`SELL` filter |
| **Offline / Instant Launch** | Requires browser & login | **Instant local launch** from `nse_data.db` (~2,500 bars/TF cached locally) |

---

## Architecture

```mermaid
flowchart LR
    TV["TradingView NSEKE Feed\n(tvdatafeed-enhanced)"] -->|Fetch up to 5,000 bars\nEAT timestamps| DL["data_loader.py\nNSEDataLoader"]
    DL <-->|WAL SQLite cache\n57 tickers × 5 TFs| DB[("nse_data.db")]
    DL --> IND["indicators.py\nEMA / BB / RSI / MACD / ATR"]
    DL --> STRAT["strategy.py\nTop-Down Nested-Fractal\nStructure Interpreter"]
    IND --> APP["app.py\n4-Pane PyWebView Terminal"]
    STRAT -->|Auto HH/HL/LH/LL lines\n& >5.0 Screener Signals| APP
    APP <-->|Auto-save on draw/edit/drag/undo\n+ TradingView Properties Modal| DS["drawing_store.py\nDrawingStore"]
    DS <-->|Atomic JSON swap| JSON[("drawings.json")]
```

---

## Key Features

### 1. Synchronized 4-Pane Pro Layout
- **Main Chart (Top-Left, 72% × 73%)**: Candlesticks or **Close-Line Mode** (`Line` / `Alt+L` for viewing clean internal price-action structure), volume histogram, interactive drawing toolbox, overlays (`EMA 20/50/200`, `Bollinger Bands`), and live status/alert bar.
- **Paired MTF Context Chart (Top-Right, 28% × 52%)**: Automatically displays a paired higher/lower timeframe of the active stock (e.g., `1D` main → `1W` MTF; `4H` main → `1D` MTF) with synchronized crosshairs, independent timeframe override, and its own persistent drawing toolbox (`<TICKER>__MTF`).
- **Oscillator Sub-Pane (Bottom-Left, 72% × 27%)**: Time-synced `RSI (14)` with 70/30 reference bands, `MACD (12, 26, 9)` with histogram, or `ATR (14)`.
- **NSE Screener & Watchlist Table (Bottom-Right, 28% × 48%)**: Click any of the **57 verified NSEKE tickers** to switch charts immediately, run non-blocking background **`Scan 5-TF Signals`**, or **`Export CSV`** (OHLCV + indicators to `exports/`).

### 2. TradingView-Style Drawing Editor & Persistence (`drawings.json`)
- Built-in interactive toolbox: **TrendLine**, **HorizontalLine**, **RayLine**, **Box / Zone**, and **VerticalLine**.
- **Right-click or double-click any drawing** to open the floating Settings modal:
  - **Name / Label** — rendered live directly on the chart as a color-coded pill badge (and on the axis).
  - **Color** — 12 TradingView swatches + custom color picker (automatically tints Box fill opacity).
  - **Thickness** — `1px` to `5px`.
  - **Line Style** — `Solid`, `Dotted`, `Dashed`, `Large Dashed`.
  - **Delete** — removes the drawing and syncs immediately.
- **Hide / Show Drawings (`Hide` / `Alt+H`)**: Temporarily hides all manual drawings, auto-strategy lines, labels, and markers without touching or overwriting `drawings.json`.
- **Price-Level Alert Badges**: Automatically checks saved `HorizontalLine` levels against the latest bar and surfaces `ALERT: HIT <Name>` or `NEAR <Name>` in the status bar.

### 3. Top-Down Nested-Fractal Market Structure Strategy (`strategy.py`)
Implements a 5-timeframe Dow-Theory / nested-fractal structure framework (`Weekly → Daily → 4H → 2H → 1H`):
- Automatically detects alternating swing pivots (**`HH`**, **`HL`**, **`LH`**, **`LL`**) and classifies each timeframe into one of five states: `BULL_IMPULSE`, `BULL_CORRECTION`, `BEAR_IMPULSE`, `BEAR_CORRECTION`, or `RANGE`.
- **`Auto: ON`** draws structure swing legs, protected **Invalidation** & **BOS Target** horizontal lines, **Range High/Low** bounds, and **Pullback / Bounce Break Trendlines** directly onto the chart (kept separate from manual drawings; customizing any auto-line promotes it to your saved `drawings.json`).
- **`Strategy` (`Alt+S`)** opens a floating modal displaying the 5-timeframe structure table, all 4 nested pairwise interpretations (`1W → 1D`, `1D → 4H`, `4H → 2H`, `2H → 1H`), and the weighted score (`Weekly: 3.0, Daily: 2.0, 4H: 1.5, 2H: 1.0, 1H: 0.5`, max `±8.0`).
- **Strict Screener Filter**: The NSE Screener displays **`BUY +X.X`** only when `score > +5.0` and **`SELL -X.X`** only when `score < -5.0`, sorting high-conviction setups to the top.

### 4. Live Market Auto-Refresh & Bar Replay
- **`Live: ON` / `Live: OFF`**: Non-blocking 60-second background poller that updates the active NSE ticker during Nairobi market hours (`09:00–15:00 EAT`) without freezing the UI.
- **`Replay` + `>` (`Alt+N`)**: Steps bar-by-bar through historical NSE price action with live recalculation of indicators, oscillators, and structure overlays.

---

## Installation & Quickstart

### Prerequisites
- **Python 3.11+** (Windows desktop with WebView2 / Edge runtime, pre-installed on Windows 10/11)

### 1. Clone & Create Virtual Environment
```powershell
git clone https://github.com/hoverkane-design/nse-charting-app.git
cd nse-charting-app
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Optional TradingView Credentials
The app works out-of-the-box in anonymous nologin mode. If you prefer authenticated TradingView sessions:
```powershell
copy .env.example .env
# Edit .env and add TV_USERNAME and TV_PASSWORD
```

### 3. Verify Data Feed & Pre-Cache NSE History (Optional)
```powershell
# Quick live check for NSEKE:SCOM
python test_tvdatafeed.py

# Pre-cache 5 timeframes (~2,500 bars each) for top 29 NSE stocks (or pass 57 for all)
python precache_nse.py 29
```

### 4. Launch the Terminal
```powershell
python app.py
```

---

## Controls & Keyboard Shortcuts

| Shortcut / Action | Behavior |
| --- | --- |
| **Start typing any ticker** + `Enter` | Instant search-anywhere jump to any `NSEKE` symbol (e.g. `SCOM`, `EQTY`, `COOP`, `DTK`, `NCBA`, `SCBK`) |
| `Alt+1` / `Alt+2` / `Alt+3` / `Alt+4` / `Alt+5` | Switch active timeframe (`1W`, `1D`, `4H`, `2H`, `1H`) |
| `Alt+L` | Toggle **Line Chart** (close-line internal structure) vs **Candlesticks** |
| `Alt+H` | Toggle **Hide / Show** all drawings & markers (preserves `drawings.json`) |
| `Alt+0` | **Reset Chart** zoom, time scale, and price auto-scale across all panes |
| `Alt+S` | Open the **Top-Down 5-Timeframe Strategy** modal |
| `Alt+R` | Force refresh current ticker from TradingView into SQLite |
| `Alt+N` | Step forward 1 bar while in **Replay** mode |
| `Ctrl+Z` | Undo last drawing (auto-persisted to `drawings.json`) |
| **Right-click / Double-click** any drawing | Open TradingView-style Properties Editor (Name, Color, Thickness, Style, Delete) |

---

## Project Structure

```text
nse-charting-app/
├── app.py               # Main 4-pane PyWebView desktop application & async live/scan tasks
├── data_loader.py       # NSEDataLoader: tvDatafeed client, 57 NSEKE tickers, SQLite WAL cache, CSV export
├── strategy.py          # Top-Down Nested-Fractal Market Structure engine & auto-drawing generator
├── drawing_store.py     # Atomic drawings.json store + injected JS TradingView editor & live label layer
├── indicators.py        # Pure pandas/numpy TA suite (EMA, BB, RSI, MACD, ATR) & >5.0 NSE screener
├── precache_nse.py      # CLI utility to batch-cache 5-TF history into nse_data.db
├── test_tvdatafeed.py   # Minimal live feed verification for NSEKE:SCOM
├── verify_app.py        # End-to-end automated verification suite
├── requirements.txt     # Python dependencies
├── .env.example         # Optional TradingView credentials template
├── nse_data.db          # Local SQLite OHLCV cache (auto-created, gitignored)
└── drawings.json        # Local persistent drawings store (auto-created, gitignored)
```

### Local Storage Schemas
- **`nse_data.db` (SQLite WAL)**:
  - `ohlcv(symbol, exchange, timeframe, timestamp, open, high, low, close, volume)` — composite primary key `(symbol, exchange, timeframe, timestamp)` for idempotent upserts.
  - `sync_meta(symbol, exchange, timeframe, last_synced_utc, bar_count)` — tracks cache freshness and triggers deep backfill when bar count `< 1,500`.
- **`drawings.json`**:
  - Keyed by ticker (`"SCOM": [...]` for main chart, `"SCOM__MTF": [...]` for paired MTF chart), storing each drawing's `type`, `points`, and `options` (`lineColor`, `fillColor`, `width`, `lineStyle`, `text`).

---

## Engineering Notes & Solved Quirks
1. **Upstream `tvdatafeed` 404**: Both `rongardF/tvdatafeed` and `StreamAlpha/tvdatafeed` return `404` on GitHub; this app pins the maintained PyPI package **`tvdatafeed-enhanced`** alongside **`websocket-client`**.
2. **`pandas 3.x` + `lightweight-charts 2.1` Timestamp Bug**: `pandas 3.x` defaults datetime columns to `datetime64[us]`, whereas `lightweight-charts 2.1` divides raw int64 timestamps by `10**9` assuming nanoseconds. `NSEDataLoader.format_for_chart()` converts timestamps to `Africa/Nairobi` (EAT) and casts explicitly to `datetime64[ns]`.
3. **TradingView `NSEKE` Ticker Aliases**: Transparently maps familiar NSE codes where TradingView uses variant tickers (e.g., `HFCK → HFCB`, `WTKL → WTK`).
4. **`lightweight-charts 2.1` PyWebView Runtime Patches**:
   - Guards `Lib.Handler.syncCharts(...)` missing trailing semicolons with leading `;` on injected IIFEs.
   - Replaces `Line.delete()` / `Histogram.delete()` (which erroneously call `legend.div.removeChild` instead of `legend.seriesContainer`) with `_safe_delete_series`.
   - Activates `SwitcherWidget` via real DOM `<button>.click()` instead of the broken `SwitcherWidget.set(str)` method, and initializes spinners on sub-charts cleanly.

---

## License
Personal / Open-Source research and trading tooling. Market data is sourced via TradingView's `NSEKE` feed; verify prices with your licensed NSE broker before executing trades.
