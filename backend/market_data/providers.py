"""Configurable live XAUUSD market data providers (WebSocket/streaming + REST fallback)."""

from abc import ABC, abstractmethod
from datetime import datetime, timedelta, timezone
import json
import logging
import threading
from typing import Any, Callable, Dict, List, Optional
import requests
import websocket

from backend.config import AppConfig, TIMEFRAME_SECONDS
from backend.market_data.models import Candle, PriceTick, ProviderMetadata
from backend.utils import ensure_utc_datetime, safe_float

logger = logging.getLogger(__name__)


class MarketDataError(Exception):
    """Base error for market data providers."""


class RateLimitError(MarketDataError):
    """Raised when an upstream provider enforces rate limiting."""


class AuthenticationError(MarketDataError):
    """Raised when provider API credentials are missing or rejected."""


class WebSocketPlanRestrictedError(MarketDataError):
    """Raised when the provider API plan does not allow WebSocket upgrades (use REST polling)."""


class BaseMarketDataProvider(ABC):
    """Abstract interface for pluggable XAUUSD market data providers."""

    def __init__(self, timeout_seconds: float = 10.0) -> None:
        self.timeout_seconds = timeout_seconds
        self.session = requests.Session()

    @property
    @abstractmethod
    def metadata(self) -> ProviderMetadata:
        """Describe provider identity and feed guarantees."""

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True when required credentials/settings are present."""

    def fetch_historical_candles(self, timeframe: str, limit: int = 300) -> List[Candle]:
        """Fetch recent OHLCV candles via REST (if supported)."""
        return []

    @abstractmethod
    def fetch_latest_price(self) -> Optional[PriceTick]:
        """Fetch the latest XAUUSD price tick via REST."""

    def stream_ticks(
        self,
        on_tick: Callable[[PriceTick], None],
        on_status: Callable[[str, Optional[str]], None],
        stop_event: threading.Event,
    ) -> None:
        """Stream live ticks via WebSocket/HTTP stream until stop_event is set or error occurs.

        Providers without streaming support raise NotImplementedError so the
        MarketDataService automatically runs REST polling.
        """
        raise NotImplementedError(f"{self.metadata.name} does not support push streaming")

    def close(self) -> None:
        try:
            self.session.close()
        except Exception:
            pass


class TwelveDataProvider(BaseMarketDataProvider):
    """Twelve Data XAU/USD provider (WebSocket streaming + REST time_series)."""

    REST_BASE = "https://api.twelvedata.com"
    WS_URL = "wss://ws.twelvedata.com/v1/quotes/price"
    INTERVAL_MAP = {"1m": "1min", "5m": "5min", "15m": "15min", "1h": "1h"}

    def __init__(self, api_key: str, timeout_seconds: float = 10.0) -> None:
        super().__init__(timeout_seconds=timeout_seconds)
        self.api_key = api_key.strip()

    @property
    def metadata(self) -> ProviderMetadata:
        return ProviderMetadata(
            name="twelvedata",
            display_name="Twelve Data (XAU/USD)",
            symbol="XAU/USD",
            feed_type="live_websocket",
            is_live=True,
            is_delayed=False,
            is_simulated=False,
            supports_websocket=True,
            supports_historical_candles=True,
            requires_api_key=True,
            notes="Real-time WebSocket ticks with REST time_series historical warmup & fallback.",
        )

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def fetch_historical_candles(self, timeframe: str, limit: int = 300) -> List[Candle]:
        if not self.is_configured():
            raise AuthenticationError("TWELVEDATA_API_KEY is not configured")
        interval = self.INTERVAL_MAP.get(timeframe)
        if not interval:
            raise ValueError(f"Unsupported timeframe for TwelveData: {timeframe}")

        resp = self.session.get(
            f"{self.REST_BASE}/time_series",
            params={
                "symbol": "XAU/USD",
                "interval": interval,
                "outputsize": min(max(limit, 10), 5000),
                "timezone": "UTC",
                "order": "ASC",
                "apikey": self.api_key,
            },
            timeout=self.timeout_seconds,
        )
        if resp.status_code == 429:
            raise RateLimitError("Twelve Data REST rate limit exceeded (HTTP 429)")
        if resp.status_code in (401, 403):
            raise AuthenticationError("Twelve Data API key rejected")
        resp.raise_for_status()
        payload = resp.json()

        if payload.get("status") == "error":
            code = payload.get("code")
            msg = payload.get("message", "Unknown Twelve Data error")
            if code == 429:
                raise RateLimitError(msg)
            if code in (401, 403):
                raise AuthenticationError(msg)
            raise MarketDataError(msg)

        values = payload.get("values") or []
        candles: List[Candle] = []
        now_utc = datetime.now(timezone.utc)
        tf_sec = TIMEFRAME_SECONDS[timeframe]

        for idx, row in enumerate(values):
            try:
                ts = ensure_utc_datetime(row["datetime"])
                is_last = idx == len(values) - 1
                is_closed = (not is_last) or (now_utc >= ts + timedelta(seconds=tf_sec))
                candles.append(
                    Candle(
                        timestamp_utc=ts,
                        open=float(row["open"]),
                        high=float(row["high"]),
                        low=float(row["low"]),
                        close=float(row["close"]),
                        volume=safe_float(row.get("volume"), 0.0) or 0.0,
                        timeframe=timeframe,
                        provider="twelvedata",
                        is_closed=is_closed,
                    )
                )
            except Exception as exc:
                logger.warning("Skipping invalid Twelve Data candle %s: %s", row, exc)
        return candles

    def fetch_latest_price(self) -> Optional[PriceTick]:
        if not self.is_configured():
            raise AuthenticationError("TWELVEDATA_API_KEY is not configured")

        resp = self.session.get(
            f"{self.REST_BASE}/price",
            params={"symbol": "XAU/USD", "apikey": self.api_key},
            timeout=self.timeout_seconds,
        )
        if resp.status_code == 429:
            raise RateLimitError("Twelve Data rate limit exceeded")
        if resp.status_code in (401, 403):
            raise AuthenticationError("Twelve Data API key rejected")
        resp.raise_for_status()
        payload = resp.json()
        if payload.get("status") == "error":
            if payload.get("code") == 429:
                raise RateLimitError(payload.get("message", "Rate limit"))
            raise MarketDataError(payload.get("message", "Twelve Data price error"))

        price = safe_float(payload.get("price"), None)
        if price is None:
            return None
        return PriceTick(
            symbol="XAUUSD",
            price=price,
            timestamp_utc=datetime.now(timezone.utc),
            provider="twelvedata",
            feed_type="rest_polling",
        )

    def stream_ticks(
        self,
        on_tick: Callable[[PriceTick], None],
        on_status: Callable[[str, Optional[str]], None],
        stop_event: threading.Event,
    ) -> None:
        if not self.is_configured():
            raise AuthenticationError("TWELVEDATA_API_KEY is not configured")

        ws_url = f"{self.WS_URL}?apikey={self.api_key}"
        stream_error: List[Exception] = []

        def on_open(ws_app: websocket.WebSocketApp) -> None:
            ws_app.send(json.dumps({"action": "subscribe", "params": {"symbols": "XAU/USD"}}))
            on_status("connected", None)

        def on_message(_ws_app: websocket.WebSocketApp, raw_msg: str) -> None:
            try:
                data = json.loads(raw_msg)
            except json.JSONDecodeError:
                return
            event = data.get("event")
            if event == "price":
                price = safe_float(data.get("price"), None)
                ts_val = data.get("timestamp")
                if price is not None and ts_val is not None:
                    tick = PriceTick(
                        symbol="XAUUSD",
                        price=price,
                        timestamp_utc=ensure_utc_datetime(ts_val),
                        provider="twelvedata",
                        volume=safe_float(data.get("day_volume"), 0.0) or 0.0,
                        is_market_open=data.get("is_market_open"),
                        feed_type="live_websocket",
                    )
                    on_tick(tick)
            elif event == "subscribe-status" and data.get("status") == "error":
                stream_error.append(MarketDataError(str(data.get("fails") or data)))

        def on_error(_ws_app: websocket.WebSocketApp, err: Any) -> None:
            msg = str(err)
            if "403" in msg or "WebSocket upgrades are not allowed" in msg:
                stream_error.append(WebSocketPlanRestrictedError(msg))
            else:
                stream_error.append(MarketDataError(msg))

        ws_app = websocket.WebSocketApp(
            ws_url,
            on_open=on_open,
            on_message=on_message,
            on_error=on_error,
        )

        def stopper() -> None:
            stop_event.wait()
            try:
                ws_app.close()
            except Exception:
                pass

        threading.Thread(target=stopper, daemon=True).start()
        ws_app.run_forever(ping_interval=15, ping_timeout=10)
        if stream_error and not stop_event.is_set():
            raise stream_error[0]


class FinnhubProvider(BaseMarketDataProvider):
    """Finnhub OANDA:XAU_USD provider (WebSocket trade stream + REST forex candles)."""

    REST_BASE = "https://finnhub.io/api/v1"
    WS_URL = "wss://ws.finnhub.io"
    RESOLUTION_MAP = {"1m": "1", "5m": "5", "15m": "15", "1h": "60"}

    def __init__(self, api_key: str, timeout_seconds: float = 10.0) -> None:
        super().__init__(timeout_seconds=timeout_seconds)
        self.api_key = api_key.strip()

    @property
    def metadata(self) -> ProviderMetadata:
        return ProviderMetadata(
            name="finnhub",
            display_name="Finnhub (OANDA:XAU_USD)",
            symbol="OANDA:XAU_USD",
            feed_type="live_websocket",
            is_live=True,
            is_delayed=False,
            is_simulated=False,
            supports_websocket=True,
            supports_historical_candles=True,
            requires_api_key=True,
            notes="Real-time WebSocket ticks for OANDA:XAU_USD with REST forex/candle warmup.",
        )

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def fetch_historical_candles(self, timeframe: str, limit: int = 300) -> List[Candle]:
        if not self.is_configured():
            raise AuthenticationError("FINNHUB_API_KEY is not configured")
        resolution = self.RESOLUTION_MAP.get(timeframe)
        if not resolution:
            raise ValueError(f"Unsupported timeframe for Finnhub: {timeframe}")

        tf_sec = TIMEFRAME_SECONDS[timeframe]
        now_utc = datetime.now(timezone.utc)
        to_ts = int(now_utc.timestamp())
        # Request slightly wider window to account for FX market closures / weekends
        from_ts = to_ts - int(limit * tf_sec * 1.8)

        resp = self.session.get(
            f"{self.REST_BASE}/forex/candle",
            params={
                "symbol": "OANDA:XAU_USD",
                "resolution": resolution,
                "from": from_ts,
                "to": to_ts,
                "token": self.api_key,
            },
            timeout=self.timeout_seconds,
        )
        if resp.status_code == 429:
            raise RateLimitError("Finnhub rate limit exceeded (HTTP 429)")
        if resp.status_code in (401, 403):
            raise AuthenticationError("Finnhub API key rejected or lacks forex candle access")
        resp.raise_for_status()
        payload = resp.json()

        if payload.get("s") == "no_data":
            return []
        if payload.get("s") != "ok":
            raise MarketDataError(f"Finnhub unexpected status: {payload}")

        timestamps = payload.get("t", [])
        opens = payload.get("o", [])
        highs = payload.get("h", [])
        lows = payload.get("l", [])
        closes = payload.get("c", [])
        volumes = payload.get("v", [0.0] * len(timestamps))

        candles: List[Candle] = []
        for idx in range(len(timestamps)):
            try:
                ts = ensure_utc_datetime(timestamps[idx])
                is_last = idx == len(timestamps) - 1
                is_closed = (not is_last) or (now_utc >= ts + timedelta(seconds=tf_sec))
                candles.append(
                    Candle(
                        timestamp_utc=ts,
                        open=float(opens[idx]),
                        high=float(highs[idx]),
                        low=float(lows[idx]),
                        close=float(closes[idx]),
                        volume=safe_float(volumes[idx], 0.0) or 0.0,
                        timeframe=timeframe,
                        provider="finnhub",
                        is_closed=is_closed,
                    )
                )
            except Exception as exc:
                logger.warning("Skipping invalid Finnhub candle at idx %s: %s", idx, exc)
        return candles[-limit:]

    def fetch_latest_price(self) -> Optional[PriceTick]:
        candles = self.fetch_historical_candles("1m", limit=2)
        if not candles:
            return None
        latest = candles[-1]
        return PriceTick(
            symbol="XAUUSD",
            price=latest.close,
            timestamp_utc=latest.timestamp_utc,
            provider="finnhub",
            volume=latest.volume,
            feed_type="rest_polling",
        )

    def stream_ticks(
        self,
        on_tick: Callable[[PriceTick], None],
        on_status: Callable[[str, Optional[str]], None],
        stop_event: threading.Event,
    ) -> None:
        if not self.is_configured():
            raise AuthenticationError("FINNHUB_API_KEY is not configured")

        ws_url = f"{self.WS_URL}?token={self.api_key}"
        stream_error: List[Exception] = []

        def on_open(ws_app: websocket.WebSocketApp) -> None:
            ws_app.send(json.dumps({"type": "subscribe", "symbol": "OANDA:XAU_USD"}))
            on_status("connected", None)

        def on_message(_ws_app: websocket.WebSocketApp, raw_msg: str) -> None:
            try:
                msg = json.loads(raw_msg)
            except json.JSONDecodeError:
                return
            if msg.get("type") == "trade":
                for item in msg.get("data", []):
                    price = safe_float(item.get("p"), None)
                    ts_val = item.get("t")
                    if price is not None and ts_val is not None:
                        tick = PriceTick(
                            symbol="XAUUSD",
                            price=price,
                            timestamp_utc=ensure_utc_datetime(ts_val),
                            provider="finnhub",
                            volume=safe_float(item.get("v"), 0.0) or 0.0,
                            feed_type="live_websocket",
                        )
                        on_tick(tick)

        def on_error(_ws_app: websocket.WebSocketApp, err: Any) -> None:
            msg = str(err)
            if "403" in msg or "WebSocket upgrades are not allowed" in msg:
                stream_error.append(WebSocketPlanRestrictedError(msg))
            else:
                stream_error.append(MarketDataError(msg))

        ws_app = websocket.WebSocketApp(
            ws_url,
            on_open=on_open,
            on_message=on_message,
            on_error=on_error,
        )

        def stopper() -> None:
            stop_event.wait()
            try:
                ws_app.close()
            except Exception:
                pass

        threading.Thread(target=stopper, daemon=True).start()
        ws_app.run_forever(ping_interval=20, ping_timeout=10)
        if stream_error and not stop_event.is_set():
            raise stream_error[0]


class OandaProvider(BaseMarketDataProvider):
    """OANDA v20 API provider for XAU_USD (HTTP pricing stream + REST candles)."""

    GRANULARITY_MAP = {"1m": "M1", "5m": "M5", "15m": "M15", "1h": "H1"}

    def __init__(self, api_key: str, account_id: str, env: str = "practice", timeout_seconds: float = 10.0) -> None:
        super().__init__(timeout_seconds=timeout_seconds)
        self.api_key = api_key.strip()
        self.account_id = account_id.strip()
        self.env = "live" if env == "live" else "practice"
        self.rest_base = (
            "https://api-fxtrade.oanda.com" if self.env == "live" else "https://api-fxpractice.oanda.com"
        )
        self.stream_base = (
            "https://stream-fxtrade.oanda.com" if self.env == "live" else "https://stream-fxpractice.oanda.com"
        )

    @property
    def metadata(self) -> ProviderMetadata:
        return ProviderMetadata(
            name="oanda",
            display_name=f"OANDA v20 ({self.env})",
            symbol="XAU_USD",
            feed_type="live_stream",
            is_live=True,
            is_delayed=False,
            is_simulated=False,
            supports_websocket=True,
            supports_historical_candles=True,
            requires_api_key=True,
            notes="OANDA v20 streaming pricing with institutional midpoint REST candles.",
        )

    def is_configured(self) -> bool:
        return bool(self.api_key and self.account_id)

    def _headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"}

    def fetch_historical_candles(self, timeframe: str, limit: int = 300) -> List[Candle]:
        if not self.is_configured():
            raise AuthenticationError("OANDA_API_KEY and OANDA_ACCOUNT_ID are required")
        gran = self.GRANULARITY_MAP.get(timeframe)
        if not gran:
            raise ValueError(f"Unsupported timeframe for OANDA: {timeframe}")

        resp = self.session.get(
            f"{self.rest_base}/v3/accounts/{self.account_id}/instruments/XAU_USD/candles",
            headers=self._headers(),
            params={"granularity": gran, "count": min(max(limit, 10), 5000), "price": "M"},
            timeout=self.timeout_seconds,
        )
        if resp.status_code == 429:
            raise RateLimitError("OANDA rate limit exceeded (HTTP 429)")
        if resp.status_code in (401, 403):
            raise AuthenticationError("OANDA credentials rejected")
        resp.raise_for_status()
        payload = resp.json()

        candles: List[Candle] = []
        for item in payload.get("candles", []):
            mid = item.get("mid") or {}
            try:
                candles.append(
                    Candle(
                        timestamp_utc=ensure_utc_datetime(item["time"]),
                        open=float(mid["o"]),
                        high=float(mid["h"]),
                        low=float(mid["l"]),
                        close=float(mid["c"]),
                        volume=safe_float(item.get("volume"), 0.0) or 0.0,
                        timeframe=timeframe,
                        provider="oanda",
                        is_closed=bool(item.get("complete", False)),
                    )
                )
            except Exception as exc:
                logger.warning("Skipping invalid OANDA candle %s: %s", item, exc)
        return candles

    def fetch_latest_price(self) -> Optional[PriceTick]:
        if not self.is_configured():
            raise AuthenticationError("OANDA_API_KEY and OANDA_ACCOUNT_ID are required")
        resp = self.session.get(
            f"{self.rest_base}/v3/accounts/{self.account_id}/pricing",
            headers=self._headers(),
            params={"instruments": "XAU_USD"},
            timeout=self.timeout_seconds,
        )
        if resp.status_code == 429:
            raise RateLimitError("OANDA rate limit exceeded")
        if resp.status_code in (401, 403):
            raise AuthenticationError("OANDA credentials rejected")
        resp.raise_for_status()
        prices = resp.json().get("prices", [])
        if not prices:
            return None
        p = prices[0]
        bid = safe_float(p.get("bids", [{}])[0].get("price"), None)
        ask = safe_float(p.get("asks", [{}])[0].get("price"), None)
        if bid is None or ask is None:
            return None
        return PriceTick(
            symbol="XAUUSD",
            price=(bid + ask) / 2.0,
            bid=bid,
            ask=ask,
            timestamp_utc=ensure_utc_datetime(p["time"]),
            provider="oanda",
            is_market_open=p.get("tradeable"),
            feed_type="rest_polling",
        )

    def stream_ticks(
        self,
        on_tick: Callable[[PriceTick], None],
        on_status: Callable[[str, Optional[str]], None],
        stop_event: threading.Event,
    ) -> None:
        if not self.is_configured():
            raise AuthenticationError("OANDA_API_KEY and OANDA_ACCOUNT_ID are required")

        url = f"{self.stream_base}/v3/accounts/{self.account_id}/pricing/stream"
        with self.session.get(
            url,
            headers=self._headers(),
            params={"instruments": "XAU_USD"},
            stream=True,
            timeout=(self.timeout_seconds, 30.0),
        ) as resp:
            if resp.status_code == 429:
                raise RateLimitError("OANDA stream rate limit exceeded")
            if resp.status_code in (401, 403):
                raise AuthenticationError("OANDA stream credentials rejected")
            resp.raise_for_status()
            on_status("connected", None)

            for raw_line in resp.iter_lines(decode_unicode=True):
                if stop_event.is_set():
                    break
                if not raw_line:
                    continue
                try:
                    item = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue
                if item.get("type") == "PRICE":
                    bid = safe_float((item.get("bids") or [{}])[0].get("price"), None)
                    ask = safe_float((item.get("asks") or [{}])[0].get("price"), None)
                    if bid is not None and ask is not None:
                        tick = PriceTick(
                            symbol="XAUUSD",
                            price=(bid + ask) / 2.0,
                            bid=bid,
                            ask=ask,
                            timestamp_utc=ensure_utc_datetime(item["time"]),
                            provider="oanda",
                            is_market_open=item.get("tradeable"),
                            feed_type="live_stream",
                        )
                        on_tick(tick)


class SwissquoteProvider(BaseMarketDataProvider):
    """Unauthenticated live XAU/USD Best-Bid-Offer quote feed via Swissquote."""

    BBO_URL = "https://forex-data-feed.swissquote.com/public-quotes/bboquotes/instrument/XAU/USD"

    @property
    def metadata(self) -> ProviderMetadata:
        return ProviderMetadata(
            name="swissquote",
            display_name="Swissquote Public BBO (XAU/USD)",
            symbol="XAU/USD",
            feed_type="live_rest_bbo",
            is_live=True,
            is_delayed=False,
            is_simulated=False,
            supports_websocket=False,
            supports_historical_candles=False,
            requires_api_key=False,
            notes=(
                "Live spot BBO quotes without an API key. Does not supply historical OHLC candles; "
                "candles are built in real time from live quotes (warmup takes time, or configure "
                "TWELVEDATA_API_KEY / OANDA_API_KEY / FINNHUB_API_KEY for instant historical warmup)."
            ),
        )

    def is_configured(self) -> bool:
        return True

    def fetch_latest_price(self) -> Optional[PriceTick]:
        resp = self.session.get(
            self.BBO_URL,
            headers={"User-Agent": "XAUUSD-PPO-Trader/1.0"},
            timeout=self.timeout_seconds,
        )
        if resp.status_code == 429:
            raise RateLimitError("Swissquote rate limit exceeded (HTTP 429)")
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, list) or not payload:
            raise MarketDataError("Empty Swissquote BBO response")

        # Prefer MT5 Standard spread profile if present, otherwise first available
        selected_feed = payload[0]
        for feed in payload:
            if feed.get("topo", {}).get("platform") == "MT5":
                selected_feed = feed
                break

        profiles = selected_feed.get("spreadProfilePrices") or []
        if not profiles:
            raise MarketDataError("Swissquote response missing spreadProfilePrices")

        selected_profile = profiles[0]
        for profile in profiles:
            if str(profile.get("spreadProfile", "")).lower() == "standard":
                selected_profile = profile
                break

        bid = safe_float(selected_profile.get("bid"), None)
        ask = safe_float(selected_profile.get("ask"), None)
        if bid is None or ask is None:
            raise MarketDataError("Invalid bid/ask in Swissquote quote")

        ts_ms = selected_feed.get("ts")
        ts_utc = ensure_utc_datetime(ts_ms) if ts_ms is not None else datetime.now(timezone.utc)
        return PriceTick(
            symbol="XAUUSD",
            price=(bid + ask) / 2.0,
            bid=bid,
            ask=ask,
            timestamp_utc=ts_utc,
            provider="swissquote",
            feed_type="live_rest_bbo",
        )


def create_provider(provider_name: str, config: AppConfig) -> BaseMarketDataProvider:
    """Instantiate the requested market data provider or auto-select based on configured credentials."""
    name = (provider_name or config.market_data_provider or "auto").strip().lower()

    if name == "auto":
        if config.twelvedata_api_key:
            name = "twelvedata"
        elif config.oanda_api_key and config.oanda_account_id:
            name = "oanda"
        elif config.finnhub_api_key:
            name = "finnhub"
        else:
            name = "swissquote"

    if name == "twelvedata":
        return TwelveDataProvider(api_key=config.twelvedata_api_key)
    if name == "finnhub":
        return FinnhubProvider(api_key=config.finnhub_api_key)
    if name == "oanda":
        return OandaProvider(
            api_key=config.oanda_api_key,
            account_id=config.oanda_account_id,
            env=config.oanda_env,
        )
    if name == "swissquote":
        return SwissquoteProvider()

    raise ValueError(
        f"Unsupported market data provider '{name}'. Choose from: auto, twelvedata, finnhub, oanda, swissquote."
    )


def list_available_providers(config: AppConfig) -> List[Dict[str, Any]]:
    """Return provider metadata and credential readiness for UI display."""
    providers = [
        TwelveDataProvider(api_key=config.twelvedata_api_key),
        FinnhubProvider(api_key=config.finnhub_api_key),
        OandaProvider(api_key=config.oanda_api_key, account_id=config.oanda_account_id, env=config.oanda_env),
        SwissquoteProvider(),
    ]
    result = []
    for p in providers:
        meta = p.metadata.to_dict()
        meta["configured"] = p.is_configured()
        result.append(meta)
        p.close()
    return result
