"""Tests for Phase 2: market data validation, candle aggregation, provider parsing, and recovery."""

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock
import time
import pytest

from backend.config import AppConfig
from backend.market_data.candle_buffer import CandleBuffer
from backend.market_data.models import Candle, PriceTick
from backend.market_data.providers import (
    AuthenticationError,
    FinnhubProvider,
    OandaProvider,
    RateLimitError,
    SwissquoteProvider,
    TwelveDataProvider,
    WebSocketPlanRestrictedError,
)
from backend.market_data.service import MarketDataService
from tests.mock_provider import MockMarketDataProvider, generate_synthetic_candles


def test_price_tick_and_candle_validation():
    tick = PriceTick(symbol="XAUUSD", price=2650.5, timestamp_utc="2026-06-01T12:00:00Z", provider="test")
    assert tick.timestamp_utc.tzinfo == timezone.utc

    with pytest.raises(ValueError):
        PriceTick(symbol="XAUUSD", price=-10.0, timestamp_utc="2026-06-01T12:00:00Z", provider="test")

    with pytest.raises(ValueError):
        PriceTick(symbol="XAUUSD", price=float("nan"), timestamp_utc="2026-06-01T12:00:00Z", provider="test")

    with pytest.raises(ValueError):
        Candle(
            timestamp_utc="2026-06-01T12:00:00Z",
            open=2650.0,
            high=2640.0,
            low=2645.0,
            close=2648.0,
        )


def test_candle_buffer_aggregation_dedup_and_gaps():
    buf = CandleBuffer(timeframe="5m", max_candles=100)
    t0 = datetime(2026, 6, 1, 10, 0, 0, tzinfo=timezone.utc)

    # Ticks within [10:00, 10:05)
    active1, closed1 = buf.ingest_tick(PriceTick("XAUUSD", 2650.0, t0 + timedelta(seconds=10), "mock"))
    assert closed1 is None
    assert active1.open == 2650.0

    active2, closed2 = buf.ingest_tick(PriceTick("XAUUSD", 2652.5, t0 + timedelta(seconds=90), "mock"))
    assert closed2 is None
    assert active2.high == 2652.5
    assert active2.close == 2652.5

    # Tick enters [10:05, 10:10) -> closes 10:00 candle
    active3, closed3 = buf.ingest_tick(PriceTick("XAUUSD", 2651.0, t0 + timedelta(minutes=5, seconds=5), "mock"))
    assert closed3 is not None
    assert closed3.is_closed is True
    assert closed3.timestamp_utc == t0
    assert active3.timestamp_utc == t0 + timedelta(minutes=5)

    # Duplicate candle ingestion should increment duplicate_count without duplicating rows
    c_dup = Candle(t0, 2650.0, 2652.5, 2650.0, 2652.5, 0.0, "5m", "mock", True)
    buf.ingest_candles([c_dup])
    assert buf.stats()["duplicate_count"] >= 1
    assert buf.count(closed_only=False) == 2

    # Missing candle gap (jump 20 mins)
    buf.ingest_candles([Candle(t0 + timedelta(minutes=25), 2653.0, 2654.0, 2652.0, 2653.5, 10.0, "5m", "mock", True)])
    assert buf.stats()["gap_count"] == 1


def test_provider_rest_parsing_and_error_handling():
    # TwelveData REST candles + 429 rate limit
    td = TwelveDataProvider(api_key="test-key")
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "status": "ok",
        "values": [
            {"datetime": "2026-06-01 10:00:00", "open": "2650.1", "high": "2651.2", "low": "2649.8", "close": "2650.9"},
            {"datetime": "2026-06-01 10:05:00", "open": "2650.9", "high": "2652.0", "low": "2650.5", "close": "2651.5"},
        ],
    }
    td.session.get = MagicMock(return_value=mock_resp)
    candles = td.fetch_historical_candles("5m", limit=2)
    assert len(candles) == 2
    assert candles[0].timestamp_utc.tzinfo == timezone.utc
    assert candles[1].close == pytest.approx(2651.5)

    rate_resp = MagicMock(status_code=429)
    td.session.get = MagicMock(return_value=rate_resp)
    with pytest.raises(RateLimitError):
        td.fetch_historical_candles("5m")

    # Finnhub REST
    fh = FinnhubProvider(api_key="fh-key")
    fh_resp = MagicMock(status_code=200)
    fh_resp.json.return_value = {
        "s": "ok",
        "t": [1780308000, 1780308300],
        "o": [2650.0, 2651.0],
        "h": [2652.0, 2653.0],
        "l": [2649.0, 2650.5],
        "c": [2651.0, 2652.5],
        "v": [12, 15],
    }
    fh.session.get = MagicMock(return_value=fh_resp)
    assert len(fh.fetch_historical_candles("5m")) == 2

    # OANDA REST auth error
    oa = OandaProvider(api_key="bad", account_id="acct")
    oa_resp = MagicMock(status_code=401)
    oa.session.get = MagicMock(return_value=oa_resp)
    with pytest.raises(AuthenticationError):
        oa.fetch_historical_candles("5m")

    # Swissquote BBO parsing
    sq = SwissquoteProvider()
    sq_resp = MagicMock(status_code=200)
    sq_resp.json.return_value = [
        {
            "topo": {"platform": "MT5", "server": "Live1"},
            "spreadProfilePrices": [{"spreadProfile": "Standard", "bid": 2650.10, "ask": 2650.50}],
            "ts": 1780308000123,
        }
    ]
    sq.session.get = MagicMock(return_value=sq_resp)
    tick = sq.fetch_latest_price()
    assert tick is not None
    assert tick.price == pytest.approx(2650.30)
    assert tick.bid == pytest.approx(2650.10)
    assert tick.ask == pytest.approx(2650.50)


def test_market_service_reconnection_and_recovery():
    hist = generate_synthetic_candles(count=30, timeframe="5m")
    ticks = [
        PriceTick("XAUUSD", 2665.0, datetime(2026, 6, 1, 3, 0, tzinfo=timezone.utc), "mock_test"),
    ]
    provider = MockMarketDataProvider(
        historical_candles=hist,
        ticks_to_emit=ticks,
        fail_first_stream_attempts=1,
    )
    cfg = AppConfig(warmup_candles=20, candle_buffer_size=100)
    svc = MarketDataService(config=cfg, provider=provider, timeframe="5m")
    svc.start()
    try:
        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline:
            st = svc.get_status()
            if st["connection_status"] == "connected" and st["latest_tick"] is not None:
                break
            time.sleep(0.1)

        final_st = svc.get_status()
        assert final_st["connection_status"] == "connected"
        assert final_st["reconnect_attempts"] >= 0
        assert final_st["buffer"]["closed_candles"] >= 20
    finally:
        svc.stop()


def test_websocket_plan_restriction_falls_back_cleanly_to_rest():
    class RestrictedWsProvider(MockMarketDataProvider):
        def stream_ticks(self, on_tick, on_status, stop_event):
            raise WebSocketPlanRestrictedError("403 Forbidden: WebSocket upgrades are not allowed")

    hist = generate_synthetic_candles(count=25, timeframe="5m")
    ticks = [
        PriceTick("XAUUSD", 2666.0, datetime(2026, 6, 1, 3, 5, tzinfo=timezone.utc), "mock_test"),
    ]
    provider = RestrictedWsProvider(historical_candles=hist, ticks_to_emit=ticks, supports_ws=True)
    cfg = AppConfig(warmup_candles=20, candle_buffer_size=100, rest_poll_interval_seconds=1.0)
    svc = MarketDataService(config=cfg, provider=provider, timeframe="5m")
    svc.start()
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            st = svc.get_status()
            if st["connection_status"] == "connected" and st["active_transport"] == "rest_polling":
                break
            time.sleep(0.1)

        st = svc.get_status()
        assert st["connection_status"] == "connected"
        assert st["active_transport"] == "rest_polling"
        assert st["last_error"] is None
    finally:
        svc.stop()
