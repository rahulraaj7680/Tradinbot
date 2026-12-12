"""Data models and validation for live XAUUSD market data."""

from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Optional, Dict, Any

from backend.utils import ensure_utc_datetime, is_valid_price, safe_float


@dataclass(frozen=True)
class ProviderMetadata:
    """Describes a market data provider and its feed characteristics."""

    name: str
    display_name: str
    symbol: str
    feed_type: str  # e.g., "live_websocket", "live_stream", "live_rest_bbo", "rest_polling", "mock_test"
    is_live: bool
    is_delayed: bool = False
    is_simulated: bool = False
    supports_websocket: bool = False
    supports_historical_candles: bool = False
    requires_api_key: bool = True
    delay_seconds: int = 0
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PriceTick:
    """Validated real-time market tick in UTC."""

    symbol: str
    price: float
    timestamp_utc: datetime
    provider: str
    bid: Optional[float] = None
    ask: Optional[float] = None
    volume: float = 0.0
    is_market_open: Optional[bool] = None
    feed_type: str = "live"

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp_utc", ensure_utc_datetime(self.timestamp_utc))
        if not is_valid_price(self.price):
            raise ValueError(f"Invalid tick price: {self.price}")
        if self.bid is not None and not is_valid_price(self.bid):
            raise ValueError(f"Invalid bid price: {self.bid}")
        if self.ask is not None and not is_valid_price(self.ask):
            raise ValueError(f"Invalid ask price: {self.ask}")
        vol = safe_float(self.volume, 0.0)
        if vol is None or vol < 0:
            vol = 0.0
        object.__setattr__(self, "volume", vol)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "price": round(self.price, 4),
            "bid": round(self.bid, 4) if self.bid is not None else None,
            "ask": round(self.ask, 4) if self.ask is not None else None,
            "spread": round(self.ask - self.bid, 4) if (self.bid is not None and self.ask is not None) else None,
            "volume": self.volume,
            "timestamp_utc": self.timestamp_utc.isoformat(),
            "provider": self.provider,
            "is_market_open": self.is_market_open,
            "feed_type": self.feed_type,
        }


@dataclass
class Candle:
    """Validated OHLCV candle aligned to a UTC bucket start timestamp."""

    timestamp_utc: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0
    timeframe: str = "5m"
    provider: str = ""
    is_closed: bool = True

    def __post_init__(self) -> None:
        self.timestamp_utc = ensure_utc_datetime(self.timestamp_utc)
        for name, val in (("open", self.open), ("high", self.high), ("low", self.low), ("close", self.close)):
            if not is_valid_price(val):
                raise ValueError(f"Invalid candle {name} price: {val}")
        self.open = float(self.open)
        self.high = float(self.high)
        self.low = float(self.low)
        self.close = float(self.close)
        if self.high < max(self.open, self.close) or self.low > min(self.open, self.close) or self.high < self.low:
            # Repair minor provider rounding discrepancies only if high >= low; otherwise reject
            if self.high < self.low:
                raise ValueError(f"Invalid candle OHLC: high ({self.high}) < low ({self.low})")
            self.high = max(self.high, self.open, self.close)
            self.low = min(self.low, self.open, self.close)
        vol = safe_float(self.volume, 0.0)
        self.volume = max(0.0, vol if vol is not None else 0.0)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp_utc": self.timestamp_utc.isoformat(),
            "time": int(self.timestamp_utc.timestamp()),
            "open": round(self.open, 4),
            "high": round(self.high, 4),
            "low": round(self.low, 4),
            "close": round(self.close, 4),
            "volume": round(self.volume, 4),
            "timeframe": self.timeframe,
            "provider": self.provider,
            "is_closed": self.is_closed,
        }
