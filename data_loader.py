"""SQLite-cached OHLCV data layer for Nairobi Securities Exchange (NSEKE) via tvDatafeed."""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import pandas as pd
from dotenv import load_dotenv
from tvDatafeed import Interval, TvDatafeed

logger = logging.getLogger(__name__)

APP_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = APP_DIR / "nse_data.db"
EXCHANGE = "NSEKE"
NAIROBI_TZ = "Africa/Nairobi"

# Supported timeframes mapped to tvDatafeed Interval enums
# Matches user's top-down strategy: Weekly -> Daily -> 4H -> 2H -> 1H
TIMEFRAMES: Dict[str, Interval] = {
    "1W": Interval.in_weekly,
    "1D": Interval.in_daily,
    "4H": Interval.in_4_hour,
    "2H": Interval.in_2_hour,
    "1H": Interval.in_1_hour,
}

# Default higher/secondary timeframe paired with each primary timeframe for MTF view
MTF_PAIR: Dict[str, str] = {
    "1W": "1D",
    "1D": "1W",
    "4H": "1D",
    "2H": "4H",
    "1H": "4H",
}

DEFAULT_FETCH_BARS = 2500
MIN_DEEP_CACHE_BARS = 1500
MIN_INCREMENTAL_BARS_BY_TF: Dict[str, int] = {
    "1W": 100,
    "1D": 600,
    "4H": 800,
    "2H": 800,
    "1H": 800,
}

# Suspended / delisted NSE counters excluded from auto-sync loops
SUSPENDED_SYMBOLS = {"BAMB", "CABL", "TCL", "KQ"}

EAT_TZ = timezone(timedelta(hours=3))


def latest_expected_nse_session_date(now_utc: Optional[datetime] = None) -> date:
    """
    Return the latest completed NSE trading session date in Nairobi time (EAT, UTC+3).
    - Mon–Fri at/after 15:30 EAT (market closes 15:00 EAT): today
    - Mon–Fri before 15:30 EAT: previous weekday
    - Sat / Sun: most recent Friday
    """
    now_eat = (now_utc or datetime.now(timezone.utc)).astimezone(EAT_TZ)
    d = now_eat.date()
    if now_eat.weekday() < 5 and (now_eat.hour < 15 or (now_eat.hour == 15 and now_eat.minute < 30)):
        d = d - timedelta(days=1)
    while d.weekday() >= 5:
        d = d - timedelta(days=1)
    return d

# Primary quick-access NSE tickers (user-requested symbols first, followed by major liquid NSE counters)
CORE_TICKERS: List[str] = [
    "SCOM",
    "CARB",
    "IMH",
    "HFCK",
    "BRIT",
]

# TradingView occasionally lists an NSE ticker under a legacy/variant symbol code.
# Users can type/select the familiar NSE code (e.g. HFCK) and we map it transparently.
SYMBOL_ALIASES: Dict[str, str] = {
    "HFCK": "HFCB",  # HF Group Plc is listed as NSEKE:HFCB on TradingView
    "WTKL": "WTK",   # Williamson Tea Kenya is listed as NSEKE:WTK on TradingView
}

# Verified & standard Nairobi Securities Exchange (NSEKE) equity counters on TradingView.
# (Any unlisted/new NSE symbol can still be queried anytime via type-to-search.)
NSE_WATCHLIST: List[str] = [
    # Core 5
    "SCOM",   # Safaricom Plc
    "CARB",   # Carbacid Investments
    "IMH",    # I&M Holdings Plc
    "HFCK",   # HF Group Plc (TradingView: HFCB)
    "BRIT",   # Britam Holdings Ltd
    # Banking (all NSE listed banks + Banking ETF)
    "EQTY",   # Equity Group Holdings Ltd
    "KCB",    # KCB Group
    "COOP",   # Co-operative Bank of Kenya
    "ABSA",   # Absa Bank Kenya Plc
    "SCBK",   # Standard Chartered Bank Kenya
    "NCBA",   # NCBA Group Plc
    "DTK",    # Diamond Trust Bank Kenya
    "SBIC",   # Stanbic Holdings Ltd
    "BKG",    # BK Group Plc
    "FMLY",   # Family Bank Limited
    "WSAB",   # WSA Banking Index ETF
    # Agriculture (all 7 NSE agricultural counters)
    "SASN",   # Sasini Plc
    "KUKZ",   # Kakuzi Plc
    "KAPC",   # Kapchorua Tea Kenya Plc
    "WTK",    # Williamson Tea Kenya Plc
    "EGAD",   # Eaagads Ltd
    "LIMT",   # Limuru Tea Plc
    "AMAC",   # Africa Mega Agricorp PLC
    # Automobiles & Accessories
    "CGEN",   # Car & General (Kenya) Plc
    "SMER",   # Sameer Africa Plc
    "EVRD",   # Eveready East Africa Plc
    # Major energy, telecom, insurance, manufacturing & new listings
    "EABL",   # East African Breweries Ltd
    "BAT",    # British American Tobacco Kenya
    "KEGN",   # KenGen Plc
    "KPLC",   # Kenya Power & Lighting Company
    "KPC",    # Kenya Pipeline Company Plc
    "SKL",    # Shri Krishana Overseas Ltd
    "QMRT",   # Quick Mart Plc
    "KNRE",   # Kenya Re-Insurance Corporation
    "JUB",    # Jubilee Holdings Ltd
    "CIC",    # CIC Insurance Group Ltd
    "LBTY",   # Liberty Kenya Holdings Ltd
    "SLAM",   # Sanlam Allianz Holdings
    "BAMB",   # Bamburi Cement
    "CTUM",   # Centum Investment Company
    "TOTL",   # TotalEnergies Marketing Kenya
    "NMG",    # Nation Media Group
    "NSE",    # Nairobi Securities Exchange Ltd
    "KQ",     # Kenya Airways
    # Remaining NSEKE equities & ETFs/REITs (alphabetical)
    "ALP",    # ALP Industrial REIT
    "BOC",    # BOC Kenya Ltd
    "CABL",   # East African Cables
    "CRWN",   # Crown Paints Kenya Ltd
    "FTGH",   # Flame Tree Group Holdings
    "GLD",    # Absa NewGold ETF
    "HAFR",   # Home Afrika Ltd
    "KURV",   # Kurwitu Ventures Ltd
    "LKL",    # Longhorn Publishers Ltd
    "NBV",    # Nairobi Business Ventures Ltd
    "OCH",    # Olympia Capital Holdings Ltd
    "PORT",   # East African Portland Cement
    "SCAN",   # WPP Scangroup Ltd
    "SGL",    # Standard Group Ltd
    "SMWF",   # Satrix MSCI World ETF
    "TCL",    # TransCentury Plc
    "TPSE",   # TPS Eastern Africa (Serena)
    "TRFC",   # TRIFIC Green USD I-REIT
    "UCHM",   # Uchumi Supermarket Ltd
    "UMME",   # Umeme Ltd
    "UNGA",   # Unga Group Ltd
    "XPRS",   # Express Kenya Ltd
]


class NSEDataLoader:
    """Fetches NSEKE OHLCV bars via tvDatafeed and caches them in local SQLite."""

    def __init__(
        self,
        db_path: Path | str = DEFAULT_DB_PATH,
        exchange: str = EXCHANGE,
        env_path: Optional[Path | str] = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.exchange = exchange
        self._env_path = Path(env_path) if env_path else APP_DIR / ".env"
        self._tv: Optional[TvDatafeed] = None
        self._tv_lock = threading.RLock()
        self._init_db()

    # ------------------------------------------------------------------
    # SQLite setup & helpers
    # ------------------------------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ohlcv (
                    symbol TEXT NOT NULL,
                    exchange TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    timestamp INTEGER NOT NULL,
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    volume REAL NOT NULL,
                    PRIMARY KEY (symbol, exchange, timeframe, timestamp)
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_ohlcv_lookup
                ON ohlcv (symbol, exchange, timeframe, timestamp ASC)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sync_meta (
                    symbol TEXT NOT NULL,
                    exchange TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    last_synced_utc TEXT NOT NULL,
                    bar_count INTEGER NOT NULL,
                    PRIMARY KEY (symbol, exchange, timeframe)
                )
                """
            )
            conn.commit()

    # ------------------------------------------------------------------
    # tvDatafeed client (lazy init, nologin with optional .env fallback)
    # ------------------------------------------------------------------
    def _get_tv(self) -> TvDatafeed:
        with self._tv_lock:
            if self._tv is not None:
                return self._tv

            if self._env_path.exists():
                load_dotenv(self._env_path)
            else:
                load_dotenv()

            username = (os.getenv("TV_USERNAME") or "").strip()
            password = (os.getenv("TV_PASSWORD") or "").strip()

            if username and password:
                logger.info("Initializing TvDatafeed with credentials from .env")
                try:
                    self._tv = TvDatafeed(username=username, password=password)
                    return self._tv
                except Exception as exc:
                    logger.warning(
                        "Authenticated TvDatafeed login failed (%s); falling back to nologin mode.",
                        exc,
                    )

            self._tv = TvDatafeed()
            return self._tv

    def _reset_tv(self) -> None:
        with self._tv_lock:
            self._tv = None

    # ------------------------------------------------------------------
    # Normalization & formatting
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize_symbol(symbol: str) -> str:
        clean = symbol.strip().upper()
        if ":" in clean:
            clean = clean.split(":", 1)[1].strip()
        return clean

    @staticmethod
    def _validate_timeframe(timeframe: str) -> str:
        tf = timeframe.strip().upper()
        if tf not in TIMEFRAMES:
            raise ValueError(f"Unsupported timeframe '{timeframe}'. Supported: {list(TIMEFRAMES)}")
        return tf

    @staticmethod
    def format_for_chart(df: pd.DataFrame) -> pd.DataFrame:
        """
        Return a clean DataFrame formatted for lightweight-charts-python 2.1 + pandas 3.x.

        IMPORTANT: pandas 3.x defaults datetime columns to datetime64[us], while
        lightweight-charts 2.1 converts timestamps via `astype('int64') // 10**9`
        assuming nanosecond precision. Casting to naive `datetime64[ns]` in
        Africa/Nairobi time guarantees accurate Nairobi market hours on the x-axis.
        """
        if df is None or df.empty:
            return pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume"])

        out = df.copy()
        if "timestamp" in out.columns:
            ts = pd.to_datetime(out["timestamp"], unit="s", utc=True)
        elif "time" in out.columns:
            ts = pd.to_datetime(out["time"], utc=True)
        else:
            ts = pd.to_datetime(out.index, utc=True)

        # Convert UTC -> Africa/Nairobi (EAT, UTC+3) and cast explicitly to datetime64[ns]
        ts_eat = ts.dt.tz_convert(NAIROBI_TZ).dt.tz_localize(None).astype("datetime64[ns]")

        result = pd.DataFrame(
            {
                "time": ts_eat.values,
                "open": pd.to_numeric(out["open"], errors="coerce").astype(float).values,
                "high": pd.to_numeric(out["high"], errors="coerce").astype(float).values,
                "low": pd.to_numeric(out["low"], errors="coerce").astype(float).values,
                "close": pd.to_numeric(out["close"], errors="coerce").astype(float).values,
                "volume": pd.to_numeric(out["volume"], errors="coerce").fillna(0.0).astype(float).values,
            }
        )
        result = result.dropna(subset=["time", "open", "high", "low", "close"])
        result = result.drop_duplicates(subset=["time"], keep="last").sort_values("time").reset_index(drop=True)
        return result

    # ------------------------------------------------------------------
    # Remote fetch & SQLite upsert
    # ------------------------------------------------------------------
    def _fetch_remote(
        self,
        symbol: str,
        timeframe: str,
        n_bars: int = DEFAULT_FETCH_BARS,
        retries: int = 1,
        timeout_sec: float = 9.0,
    ) -> Optional[pd.DataFrame]:
        interval = TIMEFRAMES[timeframe]
        n_bars = max(10, min(int(n_bars), 5000))
        tv_symbol = SYMBOL_ALIASES.get(symbol, symbol)

        last_err: Optional[Exception] = None
        with self._tv_lock:
            for attempt in range(retries + 1):
                try:
                    tv = self._get_tv()
                    pool = ThreadPoolExecutor(max_workers=1)
                    fut = pool.submit(
                        tv.get_hist,
                        symbol=tv_symbol,
                        exchange=self.exchange,
                        interval=interval,
                        n_bars=n_bars,
                    )
                    try:
                        df = fut.result(timeout=timeout_sec)
                    except FuturesTimeoutError:
                        pool.shutdown(wait=False, cancel_futures=True)
                        raise TimeoutError(
                            f"Timed out after {timeout_sec:.0f}s fetching {self.exchange}:{tv_symbol} ({timeframe})"
                        )
                    else:
                        pool.shutdown(wait=False)

                    if df is not None and not df.empty:
                        return df
                    # tvDatafeed returns None without raising on dropped sockets; reset client before retry
                    self._reset_tv()
                except Exception as exc:
                    last_err = exc
                    logger.warning(
                        "Fetch attempt %d/%d failed for %s:%s (%s): %s",
                        attempt + 1,
                        retries + 1,
                        self.exchange,
                        tv_symbol,
                        timeframe,
                        exc,
                    )
                    self._reset_tv()
                if attempt < retries:
                    time.sleep(0.6 * (attempt + 1))

        if last_err:
            logger.error("Failed fetching %s:%s (%s): %s", self.exchange, tv_symbol, timeframe, last_err)
        return None

    def _upsert_dataframe(self, symbol: str, timeframe: str, df: pd.DataFrame) -> int:
        if df is None or df.empty:
            return 0

        idx = pd.to_datetime(df.index, utc=True)
        timestamps = (idx.astype("datetime64[ns, UTC]").astype("int64") // 10**9).tolist()

        rows = [
            (
                symbol,
                self.exchange,
                timeframe,
                int(ts),
                float(o),
                float(h),
                float(l),
                float(c),
                float(v if pd.notna(v) else 0.0),
            )
            for ts, o, h, l, c, v in zip(
                timestamps,
                df["open"],
                df["high"],
                df["low"],
                df["close"],
                df["volume"],
            )
            if pd.notna(o) and pd.notna(h) and pd.notna(l) and pd.notna(c)
        ]
        if not rows:
            return 0

        now_utc = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO ohlcv (symbol, exchange, timeframe, timestamp, open, high, low, close, volume)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, exchange, timeframe, timestamp) DO UPDATE SET
                    open = excluded.open,
                    high = excluded.high,
                    low = excluded.low,
                    close = excluded.close,
                    volume = excluded.volume
                """,
                rows,
            )
            count = conn.execute(
                """
                SELECT COUNT(*) FROM ohlcv
                WHERE symbol = ? AND exchange = ? AND timeframe = ?
                """,
                (symbol, self.exchange, timeframe),
            ).fetchone()[0]
            conn.execute(
                """
                INSERT INTO sync_meta (symbol, exchange, timeframe, last_synced_utc, bar_count)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(symbol, exchange, timeframe) DO UPDATE SET
                    last_synced_utc = excluded.last_synced_utc,
                    bar_count = excluded.bar_count
                """,
                (symbol, self.exchange, timeframe, now_utc, int(count)),
            )
            conn.commit()
        return len(rows)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def load_cached(self, symbol: str, timeframe: str) -> pd.DataFrame:
        """Load cached OHLCV bars from SQLite without hitting the network."""
        sym = self._normalize_symbol(symbol)
        tf = self._validate_timeframe(timeframe)

        with self._connect() as conn:
            df = pd.read_sql_query(
                """
                SELECT timestamp, open, high, low, close, volume
                FROM ohlcv
                WHERE symbol = ? AND exchange = ? AND timeframe = ?
                ORDER BY timestamp ASC
                """,
                conn,
                params=(sym, self.exchange, tf),
            )
            # Keep the open live Weekly candle synced with newer Daily bars from the same week
            # so 1W never lags behind 1D mid-week (e.g., Monday 1W close vs Tuesday/Friday 1D close).
            if tf == "1W" and not df.empty:
                last_w_ts = int(df["timestamp"].iloc[-1])
                d_rows = conn.execute(
                    """
                    SELECT timestamp, open, high, low, close, volume
                    FROM ohlcv
                    WHERE symbol = ? AND exchange = ? AND timeframe = '1D' AND timestamp >= ?
                    ORDER BY timestamp ASC
                    """,
                    (sym, self.exchange, last_w_ts),
                ).fetchall()
                if d_rows:
                    w_hi = max(float(df["high"].iloc[-1]), max(float(r[2]) for r in d_rows))
                    w_lo = min(float(df["low"].iloc[-1]), min(float(r[3]) for r in d_rows))
                    w_close = float(d_rows[-1][4])
                    w_vol = max(float(df["volume"].iloc[-1]), sum(float(r[5]) for r in d_rows))
                    idx_last = df.index[-1]
                    df.at[idx_last, "high"] = w_hi
                    df.at[idx_last, "low"] = w_lo
                    df.at[idx_last, "close"] = w_close
                    df.at[idx_last, "volume"] = w_vol
        return self.format_for_chart(df)

    def get_sync_info(self, symbol: str, timeframe: str) -> Optional[Tuple[str, int]]:
        """Return (last_synced_utc, bar_count) if cached, else None."""
        sym = self._normalize_symbol(symbol)
        tf = self._validate_timeframe(timeframe)
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT last_synced_utc, bar_count FROM sync_meta
                WHERE symbol = ? AND exchange = ? AND timeframe = ?
                """,
                (sym, self.exchange, tf),
            ).fetchone()
        return (row[0], int(row[1])) if row else None

    def list_cached_symbols(self, timeframe: str = "1D") -> List[str]:
        """Return all symbols cached in SQLite for a given timeframe."""
        tf = self._validate_timeframe(timeframe)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT symbol FROM ohlcv
                WHERE exchange = ? AND timeframe = ?
                ORDER BY symbol ASC
                """,
                (self.exchange, tf),
            ).fetchall()
        return [r[0] for r in rows]

    def get_last_bar_timestamp(self, symbol: str, timeframe: str) -> Optional[int]:
        """Return latest cached bar UNIX timestamp (seconds) or None."""
        sym = self._normalize_symbol(symbol)
        tf = self._validate_timeframe(timeframe)
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT MAX(timestamp) FROM ohlcv
                WHERE symbol = ? AND exchange = ? AND timeframe = ?
                """,
                (sym, self.exchange, tf),
            ).fetchone()
        return int(row[0]) if (row and row[0] is not None) else None

    def is_stale(
        self,
        symbol: str,
        timeframe: str,
        respect_cooldown: bool = True,
        cooldown_hours: float = 10.0,
    ) -> bool:
        """
        Return True if `(symbol, timeframe)` is missing or behind the latest completed
        NSE trading session. Skips suspended/delisted counters and avoids re-fetching
        illiquid counters that were already synced after the latest session close.
        """
        sym = self._normalize_symbol(symbol)
        tf = self._validate_timeframe(timeframe)
        if sym in SUSPENDED_SYMBOLS:
            return False

        last_ts = self.get_last_bar_timestamp(sym, tf)
        if last_ts is None:
            return True

        expected_day = latest_expected_nse_session_date()
        expected_ref = (
            expected_day - timedelta(days=expected_day.weekday())
            if tf == "1W"
            else expected_day
        )
        last_bar_date = datetime.fromtimestamp(last_ts, tz=timezone.utc).astimezone(EAT_TZ).date()
        if last_bar_date >= expected_ref:
            if tf != "1W":
                return False
            # For 1W, the bar timestamp is Monday's date; mid-week it is still stale if not synced
            # after the latest completed NSE session close.
            meta_w = self.get_sync_info(sym, tf)
            if meta_w and meta_w[0]:
                try:
                    synced_dt = datetime.fromisoformat(meta_w[0])
                    if synced_dt.tzinfo is None:
                        synced_dt = synced_dt.replace(tzinfo=timezone.utc)
                    synced_eat = synced_dt.astimezone(EAT_TZ)
                    session_close_eat = datetime(
                        expected_day.year, expected_day.month, expected_day.day, 15, 15, tzinfo=EAT_TZ
                    )
                    if synced_eat >= session_close_eat:
                        return False
                except Exception:
                    return False
            else:
                return False

        if respect_cooldown:
            meta = self.get_sync_info(sym, tf)
            if meta and meta[0]:
                try:
                    synced_dt = datetime.fromisoformat(meta[0])
                    if synced_dt.tzinfo is None:
                        synced_dt = synced_dt.replace(tzinfo=timezone.utc)
                    synced_eat = synced_dt.astimezone(EAT_TZ)
                    session_close_eat = datetime(
                        expected_day.year, expected_day.month, expected_day.day, 15, 15, tzinfo=EAT_TZ
                    )
                    if synced_eat >= session_close_eat:
                        return False
                    age_hours = (datetime.now(timezone.utc) - synced_dt.astimezone(timezone.utc)).total_seconds() / 3600.0
                    if age_hours < cooldown_hours:
                        return False
                except Exception:
                    pass
        return True

    def list_stale_series(
        self,
        symbols: Optional[Iterable[str]] = None,
        timeframes: Iterable[str] = tuple(TIMEFRAMES.keys()),
        respect_cooldown: bool = True,
    ) -> List[Tuple[str, str, Optional[str]]]:
        """Return list of `(symbol, timeframe, last_bar_date_str)` that are missing or stale."""
        if symbols is None:
            with self._connect() as conn:
                db_syms = [
                    r[0]
                    for r in conn.execute(
                        "SELECT DISTINCT symbol FROM ohlcv WHERE exchange = ? ORDER BY symbol",
                        (self.exchange,),
                    ).fetchall()
                ]
            sym_list = sorted(set(db_syms) | set(NSE_WATCHLIST))
        else:
            sym_list = [self._normalize_symbol(s) for s in symbols]

        tfs = [self._validate_timeframe(t) for t in timeframes]
        stale: List[Tuple[str, str, Optional[str]]] = []
        for sym in sym_list:
            if sym in SUSPENDED_SYMBOLS:
                continue
            for tf in tfs:
                if self.is_stale(sym, tf, respect_cooldown=respect_cooldown):
                    ts = self.get_last_bar_timestamp(sym, tf)
                    last_str = (
                        datetime.fromtimestamp(ts, tz=timezone.utc).astimezone(EAT_TZ).strftime("%Y-%m-%d")
                        if ts is not None
                        else None
                    )
                    stale.append((sym, tf, last_str))
        return stale

    def refresh(
        self,
        symbol: str,
        timeframe: str,
        n_bars: int = DEFAULT_FETCH_BARS,
        incremental: bool = True,
    ) -> pd.DataFrame:
        """
        Fetch fresh OHLCV bars from TradingView and upsert into SQLite.

        Switches to fast 300-bar incremental updates once the local SQLite cache
        holds deep history for that timeframe (`MIN_INCREMENTAL_BARS_BY_TF`),
        and touches `sync_meta` when remote returns data so illiquid counters
        don't re-trigger stale loops.
        """
        sym = self._normalize_symbol(symbol)
        tf = self._validate_timeframe(timeframe)

        fetch_count = n_bars
        if incremental:
            meta = self.get_sync_info(sym, tf)
            min_deep = MIN_INCREMENTAL_BARS_BY_TF.get(tf, MIN_DEEP_CACHE_BARS)
            if meta is not None and meta[1] >= min_deep:
                fetch_count = min(n_bars, 300)

        remote_df = self._fetch_remote(sym, tf, n_bars=fetch_count)
        if remote_df is not None and not remote_df.empty:
            self._upsert_dataframe(sym, tf, remote_df)

        return self.load_cached(sym, tf)

    def refresh_all_timeframes(
        self,
        symbol: str,
        only_stale: bool = False,
        timeframes: Iterable[str] = tuple(TIMEFRAMES.keys()),
        pause_sec: float = 0.2,
    ) -> Dict[str, int]:
        """Refresh all 5 timeframes for a single symbol (optionally only stale ones)."""
        sym = self._normalize_symbol(symbol)
        counts: Dict[str, int] = {}
        for tf in [self._validate_timeframe(t) for t in timeframes]:
            if only_stale and not self.is_stale(sym, tf, respect_cooldown=True):
                meta = self.get_sync_info(sym, tf)
                counts[tf] = meta[1] if meta else 0
                continue
            df = self.refresh(sym, tf, n_bars=DEFAULT_FETCH_BARS, incremental=True)
            counts[tf] = len(df)
            if pause_sec > 0:
                time.sleep(pause_sec)
        return counts

    def sync_stale_series(
        self,
        symbols: Optional[Iterable[str]] = None,
        timeframes: Iterable[str] = tuple(TIMEFRAMES.keys()),
        respect_cooldown: bool = True,
        pause_sec: float = 0.25,
        progress_cb: Optional[Callable[[int, int, str, str, int, Optional[str]], None]] = None,
    ) -> Dict[str, Any]:
        """Incrementally sync every missing or stale `(symbol, timeframe)` in SQLite."""
        stale = self.list_stale_series(
            symbols=symbols,
            timeframes=timeframes,
            respect_cooldown=respect_cooldown,
        )
        total = len(stale)
        updated = 0
        failed: List[str] = []

        for idx, (sym, tf, _prev_dt) in enumerate(stale, start=1):
            df = self.refresh(sym, tf, n_bars=DEFAULT_FETCH_BARS, incremental=True)
            n = len(df)
            last_dt = str(df["time"].iloc[-1])[:10] if n > 0 else None
            if n > 0:
                updated += 1
            else:
                failed.append(f"{sym}:{tf}")
            if progress_cb:
                try:
                    progress_cb(idx, total, sym, tf, n, last_dt)
                except Exception:
                    pass
            if pause_sec > 0 and idx < total:
                time.sleep(pause_sec)

        return {
            "checked_stale": total,
            "updated": updated,
            "failed_count": len(failed),
            "failed": failed,
        }

    def get_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1D",
        n_bars: int = DEFAULT_FETCH_BARS,
        force_refresh: bool = False,
        auto_refresh_stale: bool = False,
    ) -> Tuple[pd.DataFrame, str]:
        """
        Get OHLCV data for `symbol` and `timeframe`.

        Returns `(df, source)` where `source` is `'cache'` or `'live'`.
        Uses SQLite cache by default so repeated launches and ticker switches are instant.
        Set `auto_refresh_stale=True` to automatically perform a fast incremental refresh
        when cached bars are behind the latest NSE session.
        """
        sym = self._normalize_symbol(symbol)
        tf = self._validate_timeframe(timeframe)

        if not force_refresh:
            if not (auto_refresh_stale and self.is_stale(sym, tf, respect_cooldown=True)):
                cached = self.load_cached(sym, tf)
                if not cached.empty:
                    return cached, "cache"

        df = self.refresh(sym, tf, n_bars=n_bars, incremental=True)
        source = "live" if not df.empty else "empty"
        return df, source

    def refresh_watchlist(
        self,
        symbols: Iterable[str] = CORE_TICKERS,
        timeframe: str = "1D",
        n_bars: int = DEFAULT_FETCH_BARS,
        only_missing: bool = False,
    ) -> Dict[str, int]:
        """Batch-fetch a list of NSE symbols into SQLite (useful for screener population)."""
        tf = self._validate_timeframe(timeframe)
        results: Dict[str, int] = {}
        for sym in symbols:
            clean = self._normalize_symbol(sym)
            if only_missing and self.get_sync_info(clean, tf) is not None:
                results[clean] = self.get_sync_info(clean, tf)[1]
                continue
            df = self.refresh(clean, tf, n_bars=n_bars, incremental=True)
            results[clean] = len(df)
        return results

    def export_csv(
        self,
        symbol: str,
        timeframe: str,
        output_dir: Path | str = APP_DIR / "exports",
        extra_df: Optional[pd.DataFrame] = None,
    ) -> Path:
        """Export OHLCV (and optional indicator columns) to a timestamped CSV file."""
        sym = self._normalize_symbol(symbol)
        tf = self._validate_timeframe(timeframe)
        df = extra_df if extra_df is not None else self.load_cached(sym, tf)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{sym}_{tf}.csv"
        df.to_csv(out_path, index=False)
        return out_path
