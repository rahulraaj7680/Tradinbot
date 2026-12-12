"""Shared utility functions for UTC timestamps, validation, and formatting."""

from datetime import datetime, timezone
import math
from typing import Any, Optional


def ensure_utc_datetime(value: Any) -> datetime:
    """Convert a datetime, ISO string, or Unix timestamp (s or ms) to UTC datetime."""
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    if isinstance(value, (int, float)):
        ts = float(value)
        if not math.isfinite(ts):
            raise ValueError(f"Invalid numeric timestamp: {value}")
        # Treat values > 1e12 as milliseconds
        if ts > 1e12:
            ts /= 1000.0
        return datetime.fromtimestamp(ts, tz=timezone.utc)

    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise ValueError("Empty timestamp string")
        # Support trailing Z or space-separated datetimes
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(raw)
        except ValueError:
            # Handle RFC3339 nanoseconds from OANDA (e.g. 2026-06-06T12:00:00.000000000+00:00)
            if "." in raw:
                head, tail = raw.split(".", 1)
                tz_part = ""
                if "+" in tail:
                    frac, tz_part = tail.split("+", 1)
                    tz_part = "+" + tz_part
                elif "-" in tail:
                    frac, tz_part = tail.split("-", 1)
                    tz_part = "-" + tz_part
                else:
                    frac = tail
                frac = frac[:6].ljust(6, "0")
                dt = datetime.fromisoformat(f"{head}.{frac}{tz_part}")
            else:
                raise
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    raise ValueError(f"Unsupported timestamp type: {type(value)}")


def floor_timestamp_to_timeframe(dt: datetime, timeframe_seconds: int) -> datetime:
    """Floor a UTC datetime to the start of its candle bucket."""
    utc_dt = ensure_utc_datetime(dt)
    epoch = int(utc_dt.timestamp())
    bucket_epoch = epoch - (epoch % timeframe_seconds)
    return datetime.fromtimestamp(bucket_epoch, tz=timezone.utc)


def is_valid_price(value: Any) -> bool:
    """Check whether a price value is finite and strictly positive."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(num) and num > 0.0


def safe_float(value: Any, default: Optional[float] = 0.0) -> Optional[float]:
    """Convert value to finite float or return default."""
    try:
        num = float(value)
        if math.isfinite(num):
            return num
    except (TypeError, ValueError):
        pass
    return default
