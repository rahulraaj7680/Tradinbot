"""Test-only mock market data provider (never used in production runtime)."""

from datetime import datetime, timedelta, timezone
import threading
from typing import Callable, List, Optional

from backend.market_data.models import Candle, PriceTick, ProviderMetadata
from backend.market_data.providers import BaseMarketDataProvider


class MockMarketDataProvider(BaseMarketDataProvider):
    """Deterministic mock provider for unit and integration tests."""

    def __init__(
        self,
        historical_candles: Optional[List[Candle]] = None,
        ticks_to_emit: Optional[List[PriceTick]] = None,
        fail_first_stream_attempts: int = 0,
        supports_ws: bool = True,
    ) -> None:
        super().__init__()
        self._historical = historical_candles or []
        self._ticks = ticks_to_emit or []
        self._fail_first = fail_first_stream_attempts
        self._stream_calls = 0
        self._supports_ws = supports_ws

    @property
    def metadata(self) -> ProviderMetadata:
        return ProviderMetadata(
            name="mock_test",
            display_name="Mock Test Provider",
            symbol="XAUUSD",
            feed_type="mock_test",
            is_live=False,
            is_simulated=True,
            supports_websocket=self._supports_ws,
            supports_historical_candles=bool(self._historical),
            requires_api_key=False,
            notes="Test-only mock provider.",
        )

    def is_configured(self) -> bool:
        return True

    def fetch_historical_candles(self, timeframe: str, limit: int = 300) -> List[Candle]:
        return list(self._historical[-limit:])

    def fetch_latest_price(self) -> Optional[PriceTick]:
        if self._ticks:
            return self._ticks[-1]
        if self._historical:
            last = self._historical[-1]
            return PriceTick(
                symbol="XAUUSD",
                price=last.close,
                timestamp_utc=last.timestamp_utc,
                provider="mock_test",
                feed_type="mock_test",
            )
        return None

    def stream_ticks(
        self,
        on_tick: Callable[[PriceTick], None],
        on_status: Callable[[str, Optional[str]], None],
        stop_event: threading.Event,
    ) -> None:
        self._stream_calls += 1
        if self._stream_calls <= self._fail_first:
            raise ConnectionError("Simulated transient WebSocket disconnect")

        on_status("connected", None)
        for tick in self._ticks:
            if stop_event.is_set():
                return
            on_tick(tick)
        # Stay open until stop_event is set
        stop_event.wait(timeout=5.0)


def generate_synthetic_candles(
    count: int = 260,
    timeframe: str = "5m",
    start_price: float = 2650.0,
    step_seconds: int = 300,
) -> List[Candle]:
    """Create deterministic valid UTC OHLCV candles for offline tests."""
    start_ts = datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc)
    candles: List[Candle] = []
    price = start_price
    for i in range(count):
        ts = start_ts + timedelta(seconds=i * step_seconds)
        delta = 0.6 if i % 3 != 0 else -0.45
        o = price
        c = round(price + delta, 4)
        h = round(max(o, c) + 0.35, 4)
        l = round(min(o, c) - 0.30, 4)
        candles.append(
            Candle(
                timestamp_utc=ts,
                open=o,
                high=h,
                low=l,
                close=c,
                volume=100.0 + (i % 25) * 5.0,
                timeframe=timeframe,
                provider="mock_test",
                is_closed=True,
            )
        )
        price = c
    return candles
