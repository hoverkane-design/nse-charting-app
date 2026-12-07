"""Quick verification script for fetching NSEKE OHLCV data via tvDatafeed."""

from tvDatafeed import Interval, TvDatafeed


def main() -> None:
    tv = TvDatafeed()
    df = tv.get_hist(
        symbol="SCOM",
        exchange="NSEKE",
        interval=Interval.in_daily,
        n_bars=500,
    )
    if df is None or df.empty:
        raise RuntimeError("tv.get_hist returned an empty DataFrame for NSEKE:SCOM")

    print(f"Fetched {len(df)} daily bars for NSEKE:SCOM")
    print(f"Columns: {list(df.columns)}")
    print(f"Index name/type: {df.index.name!r} / {type(df.index).__name__}")
    print("\nHead:")
    print(df.head(3))
    print("\nTail:")
    print(df.tail(3))


if __name__ == "__main__":
    main()
