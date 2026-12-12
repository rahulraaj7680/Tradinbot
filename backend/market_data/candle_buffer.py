"""Thread-safe rolling candle buffer and tick-to-candle aggregator."""

from collections import OrderedDict
from datetime import datetime, timedelta, timezone
import threading
from typing import Dict, List, Optional, Tuple
import pandas as pd

from backend.config import TIMEFRAME_SECONDS
from backend.market_data.models import Candle, PriceTick
from backend.utils import ensure_utc_datetime, floor_timestamp_to_timeframe


class CandleBuffer:
    """Maintains a rolling UTC-aligned OHLCV candle buffer and aggregates live ticks."""

    def __init__(self, timeframe: str = "5m", max_candles: int = 500) -> None:
        if timeframe not in TIMEFRAME_SECONDS:
            raise ValueError(f"Unsupported timeframe '{timeframe}'. Must be one of {list(TIMEFRAME_SECONDS)}")
        self.timeframe = timeframe
        self.timeframe_seconds = TIMEFRAME_SECONDS[timeframe]
        self.max_candles = max_candles
        self._lock = threading.RLock()
        self._candles: "OrderedDict[datetime, Candle]" = OrderedDict()
        self._one_min_candles: "OrderedDict[datetime, Candle]" = OrderedDict()
        self.duplicate_count: int = 0
        self.gap_count: int = 0
        self.invalid_count: int = 0

    def clear(self) -> None:
        with self._lock:
            self._candles.clear()
            self._one_min_candles.clear()
            self.duplicate_count = 0
            self.gap_count = 0
            self.invalid_count = 0

    def ingest_candles(self, candles: List[Candle]) -> List[Candle]:
        """Insert or update historical/polled candles in chronological UTC order.

        Returns any newly closed candles added.
        """
        newly_closed: List[Candle] = []
        with self._lock:
            valid: List[Candle] = []
            for c in candles:
                try:
                    bucket_ts = floor_timestamp_to_timeframe(c.timestamp_utc, self.timeframe_seconds)
                    normalized = Candle(
                        timestamp_utc=bucket_ts,
                        open=c.open,
                        high=c.high,
                        low=c.low,
                        close=c.close,
                        volume=c.volume,
                        timeframe=self.timeframe,
                        provider=c.provider,
                        is_closed=c.is_closed,
                    )
                    valid.append(normalized)
                except ValueError:
                    self.invalid_count += 1

            valid.sort(key=lambda item: item.timestamp_utc)
            for c in valid:
                existed = c.timestamp_utc in self._candles
                if existed:
                    prev = self._candles[c.timestamp_utc]
                    if prev.is_closed and c.is_closed and prev.close == c.close and prev.high == c.high and prev.low == c.low:
                        self.duplicate_count += 1
                    was_closed = prev.is_closed
                    self._candles[c.timestamp_utc] = c
                    if not was_closed and c.is_closed:
                        newly_closed.append(c)
                else:
                    self._candles[c.timestamp_utc] = c
                    if c.is_closed:
                        newly_closed.append(c)

            self._sort_and_trim_locked()
            self._recount_gaps_locked()
        return newly_closed

    def ingest_tick(self, tick: PriceTick) -> Tuple[Candle, Optional[Candle]]:
        """Aggregate a validated live tick into the current candle bucket.

        Returns (active_candle, completed_candle_or_none).
        """
        with self._lock:
            bucket_ts = floor_timestamp_to_timeframe(tick.timestamp_utc, self.timeframe_seconds)
            completed: Optional[Candle] = None

            # Update 1-minute sub-candle buffer for 1m volatility/momentum fidelity
            one_min_ts = floor_timestamp_to_timeframe(tick.timestamp_utc, 60)
            self._upsert_tick_in_map(self._one_min_candles, one_min_ts, tick, "1m", max_len=max(1000, self.max_candles * 5))

            # Close any older open candles before bucket_ts
            for ts, existing in list(self._candles.items()):
                if ts < bucket_ts and not existing.is_closed:
                    existing.is_closed = True
                    completed = existing

            if bucket_ts in self._candles:
                active = self._candles[bucket_ts]
                # Ignore out-of-order stale ticks for an already-closed candle
                if active.is_closed:
                    self.duplicate_count += 1
                    return active, completed
                active.high = max(active.high, tick.price)
                active.low = min(active.low, tick.price)
                active.close = tick.price
                active.volume += tick.volume
                active.provider = tick.provider
            else:
                active = Candle(
                    timestamp_utc=bucket_ts,
                    open=tick.price,
                    high=tick.price,
                    low=tick.price,
                    close=tick.price,
                    volume=tick.volume,
                    timeframe=self.timeframe,
                    provider=tick.provider,
                    is_closed=False,
                )
                self._candles[bucket_ts] = active
                self._sort_and_trim_locked()
                self._recount_gaps_locked()

            return active, completed

    def flush_elapsed_candle(self, now_utc: Optional[datetime] = None) -> Optional[Candle]:
        """Mark the latest open candle as closed if its UTC bucket end time has elapsed."""
        now = ensure_utc_datetime(now_utc or datetime.now(timezone.utc))
        with self._lock:
            if not self._candles:
                return None
            last_ts = next(reversed(self._candles))
            last_candle = self._candles[last_ts]
            bucket_end = last_ts + timedelta(seconds=self.timeframe_seconds)
            if not last_candle.is_closed and now >= bucket_end:
                last_candle.is_closed = True
                return last_candle
        return None

    def get_candles(self, include_open: bool = True, limit: Optional[int] = None) -> List[Candle]:
        with self._lock:
            items = list(self._candles.values())
            if not include_open:
                items = [c for c in items if c.is_closed]
            if limit is not None and limit > 0:
                items = items[-limit:]
            return [
                Candle(
                    timestamp_utc=c.timestamp_utc,
                    open=c.open,
                    high=c.high,
                    low=c.low,
                    close=c.close,
                    volume=c.volume,
                    timeframe=c.timeframe,
                    provider=c.provider,
                    is_closed=c.is_closed,
                )
                for c in items
            ]

    def get_dataframe(self, include_open: bool = False) -> pd.DataFrame:
        """Return a UTC-indexed OHLCV DataFrame sorted chronologically."""
        candles = self.get_candles(include_open=include_open)
        if not candles:
            return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
        records = [
            {
                "Date": c.timestamp_utc,
                "Open": c.open,
                "High": c.high,
                "Low": c.low,
                "Close": c.close,
                "Volume": c.volume,
            }
            for c in candles
        ]
        df = pd.DataFrame(records).set_index("Date")
        df.index = pd.DatetimeIndex(df.index, tz="UTC")
        return df.sort_index()

    def get_one_minute_dataframe(self) -> pd.DataFrame:
        """Return recent 1m sub-candles collected from live ticks, if any."""
        with self._lock:
            items = list(self._one_min_candles.values())
        if not items:
            return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
        records = [
            {
                "Date": c.timestamp_utc,
                "Open": c.open,
                "High": c.high,
                "Low": c.low,
                "Close": c.close,
                "Volume": c.volume,
            }
            for c in items
        ]
        df = pd.DataFrame(records).set_index("Date")
        df.index = pd.DatetimeIndex(df.index, tz="UTC")
        return df.sort_index()

    def count(self, closed_only: bool = True) -> int:
        with self._lock:
            if closed_only:
                return sum(1 for c in self._candles.values() if c.is_closed)
            return len(self._candles)

    def stats(self) -> Dict[str, int]:
        with self._lock:
            closed_count = sum(1 for c in self._candles.values() if c.is_closed)
            return {
                "total_candles": len(self._candles),
                "closed_candles": closed_count,
                "duplicate_count": self.duplicate_count,
                "gap_count": self.gap_count,
                "invalid_count": self.invalid_count,
            }

    def _upsert_tick_in_map(
        self,
        target: "OrderedDict[datetime, Candle]",
        bucket_ts: datetime,
        tick: PriceTick,
        tf: str,
        max_len: int,
    ) -> None:
        if bucket_ts in target:
            c = target[bucket_ts]
            c.high = max(c.high, tick.price)
            c.low = min(c.low, tick.price)
            c.close = tick.price
            c.volume += tick.volume
        else:
            for ts, existing in list(target.items()):
                if ts < bucket_ts:
                    existing.is_closed = True
            target[bucket_ts] = Candle(
                timestamp_utc=bucket_ts,
                open=tick.price,
                high=tick.price,
                low=tick.price,
                close=tick.price,
                volume=tick.volume,
                timeframe=tf,
                provider=tick.provider,
                is_closed=False,
            )
            if len(target) > max_len:
                keys = sorted(target.keys())
                for k in keys[:-max_len]:
                    target.pop(k, None)

    def _sort_and_trim_locked(self) -> None:
        sorted_items = sorted(self._candles.items(), key=lambda kv: kv[0])
        if len(sorted_items) > self.max_candles:
            sorted_items = sorted_items[-self.max_candles :]
        self._candles = OrderedDict(sorted_items)

    def _recount_gaps_locked(self) -> None:
        keys = list(self._candles.keys())
        gaps = 0
        for i in range(1, len(keys)):
            delta = (keys[i] - keys[i - 1]).total_seconds()
            if delta > self.timeframe_seconds * 1.5:
                gaps += 1
        self.gap_count = gaps
