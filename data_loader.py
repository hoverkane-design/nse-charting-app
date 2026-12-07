"""SQLite-cached OHLCV data layer for Nairobi Securities Exchange (NSEKE) via tvDatafeed."""

from __future__ import annotations

import logging
import os
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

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

# Complete Nairobi Securities Exchange (NSEKE) ticker universe (67 counters)
# Core 5 first, followed by major liquid blue chips, then the rest alphabetically.
NSE_WATCHLIST: List[str] = [
    # Core 5
    "SCOM",   # Safaricom Plc
    "CARB",   # Carbacid Investments
    "IMH",    # I&M Holdings Plc
    "HFCK",   # HF Group Plc (TradingView: HFCB)
    "BRIT",   # Britam Holdings Ltd
    # Major liquid banking, telecom, energy, insurance & consumer counters
    "EQTY",   # Equity Group Holdings Ltd
    "KCB",    # KCB Group
    "COOP",   # Co-operative Bank of Kenya
    "ABSA",   # Absa Bank Kenya Plc
    "SCBK",   # Standard Chartered Bank Kenya
    "NCBA",   # NCBA Group Plc
    "DTK",    # Diamond Trust Bank Kenya
    "SBIC",   # Stanbic Holdings Ltd
    "BKG",    # BK Group Plc
    "FMLY",   # Family Bank Ltd
    "EABL",   # East African Breweries Ltd
    "BAT",    # British American Tobacco Kenya
    "KEGN",   # KenGen Plc
    "KPLC",   # Kenya Power & Lighting Company
    "KPC",    # Kenya Pipeline Company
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
    # Full remaining NSE counters (alphabetical)
    "ALP",    # ALP Real Estate Investment Trust
    "AMAC",   # Africa Mega Agricorp
    "BOC",    # BOC Kenya Ltd
    "CABL",   # East African Cables
    "CGEN",   # Car & General Kenya Ltd
    "CRWN",   # Crown Paints Kenya Ltd
    "EGAD",   # Eaagads Ltd
    "EVRD",   # Eveready East Africa Ltd
    "FTGH",   # Flame Tree Group Holdings
    "GLD",    # Absa NewGold ETF
    "HAFR",   # Home Afrika Ltd
    "HBE",    # Homeboyz Entertainment
    "KAPC",   # Kapchorua Tea Company Ltd
    "KPLC-P4",# Kenya Power 4% Preference Shares
    "KPLC-P7",# Kenya Power 7% Preference Shares
    "KUKZ",   # Kakuzi Ltd
    "KURV",   # Kurwitu Ventures Ltd
    "LAPR",   # Laptrust Imara Income-REIT
    "LIMT",   # Limuru Tea Company Ltd
    "LKL",    # Longhorn Publishers Ltd
    "NBV",    # Nairobi Business Ventures Ltd
    "OCH",    # Olympia Capital Holdings Ltd
    "ORCH",   # Kenya Orchards Ltd
    "PORT",   # East African Portland Cement
    "SASN",   # Sasini Tea & Coffee Ltd
    "SCAN",   # WPP Scangroup Ltd
    "SGL",    # Standard Group Ltd
    "SKL",    # Shri Krishana Overseas Ltd
    "SMER",   # Sameer Africa Plc
    "SMWF",   # Satrix MSCI World Feeder ETF
    "TCL",    # TransCentury Plc
    "TPSE",   # TPS Eastern Africa (Serena)
    "TRFC",   # TRIFIC Green USD I-REIT
    "UCHM",   # Uchumi Supermarket Ltd
    "UMME",   # Umeme Ltd
    "UNGA",   # Unga Group Ltd
    "WTK",    # Williamson Tea Kenya Ltd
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
        n_bars: int = 5000,
        retries: int = 1,
        timeout_sec: float = 12.0,
    ) -> Optional[pd.DataFrame]:
        interval = TIMEFRAMES[timeframe]
        n_bars = max(10, min(int(n_bars), 5000))
        tv_symbol = SYMBOL_ALIASES.get(symbol, symbol)

        last_err: Optional[Exception] = None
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

    def refresh(
        self,
        symbol: str,
        timeframe: str,
        n_bars: int = DEFAULT_FETCH_BARS,
        incremental: bool = True,
    ) -> pd.DataFrame:
        """
        Fetch fresh OHLCV bars from TradingView and upsert into SQLite.

        Requests ~2,500 bars by default (up to 5,000). Only switches to fast
        300-bar incremental updates once the local SQLite cache already holds
        deep history (`>= MIN_DEEP_CACHE_BARS`), so shallow caches automatically
        backfill to ~2,000+ bars.
        """
        sym = self._normalize_symbol(symbol)
        tf = self._validate_timeframe(timeframe)

        fetch_count = n_bars
        if incremental:
            meta = self.get_sync_info(sym, tf)
            if meta is not None and meta[1] >= MIN_DEEP_CACHE_BARS:
                fetch_count = min(n_bars, 300)

        remote_df = self._fetch_remote(sym, tf, n_bars=fetch_count)
        if remote_df is not None and not remote_df.empty:
            self._upsert_dataframe(sym, tf, remote_df)

        return self.load_cached(sym, tf)

    def get_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1D",
        n_bars: int = DEFAULT_FETCH_BARS,
        force_refresh: bool = False,
    ) -> Tuple[pd.DataFrame, str]:
        """
        Get OHLCV data for `symbol` and `timeframe`.

        Returns `(df, source)` where `source` is `'cache'` or `'live'`.
        Uses SQLite cache by default so repeated launches and ticker switches are instant.
        """
        sym = self._normalize_symbol(symbol)
        tf = self._validate_timeframe(timeframe)

        if not force_refresh:
            cached = self.load_cached(sym, tf)
            if not cached.empty:
                return cached, "cache"

        df = self.refresh(sym, tf, n_bars=n_bars, incremental=force_refresh)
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
