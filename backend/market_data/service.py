"""Background market data ingestion service with WebSocket + REST fallback and backoff."""

from datetime import datetime, timezone
import logging
import random
import threading
import time
from typing import Any, Callable, Dict, Optional

from backend.config import AppConfig
from backend.market_data.candle_buffer import CandleBuffer
from backend.market_data.models import Candle, PriceTick
from backend.market_data.providers import (
    AuthenticationError,
    BaseMarketDataProvider,
    RateLimitError,
    WebSocketPlanRestrictedError,
    create_provider,
)

logger = logging.getLogger(__name__)


class MarketDataService:
    """Manages live XAUUSD ingestion in a non-blocking background thread."""

    def __init__(
        self,
        config: AppConfig,
        provider: Optional[BaseMarketDataProvider] = None,
        timeframe: Optional[str] = None,
        on_tick: Optional[Callable[[PriceTick, Candle], None]] = None,
        on_completed_candle: Optional[Callable[[Candle], None]] = None,
        on_status_change: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_candles_bootstrapped: Optional[Callable[[], None]] = None,
    ) -> None:
        self.config = config
        self.timeframe = timeframe or config.default_timeframe
        self.provider = provider or create_provider(config.market_data_provider, config)
        self.candle_buffer = CandleBuffer(timeframe=self.timeframe, max_candles=config.candle_buffer_size)

        self._on_tick = on_tick
        self._on_completed_candle = on_completed_candle
        self._on_status_change = on_status_change
        self._on_candles_bootstrapped = on_candles_bootstrapped
        self._ws_disabled_for_session: bool = False

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._flush_thread: Optional[threading.Thread] = None

        self.connection_status: str = "disconnected"
        self.active_transport: str = "none"
        self.last_error: Optional[str] = None
        self.reconnect_attempts: int = 0
        self.latest_tick: Optional[PriceTick] = None
        self.previous_price: Optional[float] = None
        self.started_at_utc: Optional[datetime] = None
        self.last_tick_at_utc: Optional[datetime] = None

    def is_running(self) -> bool:
        with self._lock:
            return self._worker_thread is not None and self._worker_thread.is_alive()

    def start(self) -> None:
        with self._lock:
            if self.is_running():
                raise RuntimeError("MarketDataService is already running")
            self._stop_event.clear()
            self.last_error = None
            self.reconnect_attempts = 0
            self.started_at_utc = datetime.now(timezone.utc)
            self._set_status("connecting", None)

            self._worker_thread = threading.Thread(
                target=self._run_loop,
                name="MarketDataWorker",
                daemon=True,
            )
            self._flush_thread = threading.Thread(
                target=self._flush_loop,
                name="CandleFlushWorker",
                daemon=True,
            )
            self._worker_thread.start()
            self._flush_thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        with self._lock:
            self._stop_event.set()
            worker = self._worker_thread
            flusher = self._flush_thread

        if worker and worker.is_alive():
            worker.join(timeout=timeout)
        if flusher and flusher.is_alive():
            flusher.join(timeout=timeout)

        try:
            self.provider.close()
        except Exception:
            pass

        with self._lock:
            self._worker_thread = None
            self._flush_thread = None
            self.active_transport = "none"
            self._set_status("disconnected", None)

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            buf_stats = self.candle_buffer.stats()
            meta = self.provider.metadata.to_dict()
            meta["configured"] = self.provider.is_configured()
            latest_tick_dict = self.latest_tick.to_dict() if self.latest_tick else None
            price_delta = None
            price_delta_pct = None
            if self.latest_tick and self.previous_price and self.previous_price > 0:
                price_delta = round(self.latest_tick.price - self.previous_price, 4)
                price_delta_pct = round((price_delta / self.previous_price) * 100.0, 5)

            return {
                "running": self.is_running(),
                "connection_status": self.connection_status,
                "active_transport": self.active_transport,
                "timeframe": self.timeframe,
                "provider": meta,
                "last_error": self.last_error,
                "reconnect_attempts": self.reconnect_attempts,
                "started_at_utc": self.started_at_utc.isoformat() if self.started_at_utc else None,
                "last_tick_at_utc": self.last_tick_at_utc.isoformat() if self.last_tick_at_utc else None,
                "latest_tick": latest_tick_dict,
                "price_delta": price_delta,
                "price_delta_pct": price_delta_pct,
                "buffer": buf_stats,
                "warmup_required": self.config.warmup_candles,
                "warmup_ready": buf_stats["closed_candles"] >= self.config.warmup_candles,
            }

    def _set_status(self, status: str, error: Optional[str]) -> None:
        with self._lock:
            self.connection_status = status
            if error is not None or status == "connected":
                self.last_error = error
        if self._on_status_change:
            try:
                self._on_status_change(self.get_status())
            except Exception as exc:
                logger.exception("Status callback failed: %s", exc)

    def _handle_incoming_tick(self, tick: PriceTick) -> None:
        with self._lock:
            if self.latest_tick is not None and self.latest_tick.price != tick.price:
                self.previous_price = self.latest_tick.price
            elif self.previous_price is None:
                self.previous_price = tick.price
            self.latest_tick = tick
            self.last_tick_at_utc = datetime.now(timezone.utc)
            if self.connection_status != "connected":
                self.connection_status = "connected"
                self.last_error = None
                self.reconnect_attempts = 0

        active_candle, completed_candle = self.candle_buffer.ingest_tick(tick)

        if self._on_tick:
            try:
                self._on_tick(tick, active_candle)
            except Exception as exc:
                logger.exception("on_tick callback failed: %s", exc)

        if completed_candle is not None and self._on_completed_candle:
            try:
                self._on_completed_candle(completed_candle)
            except Exception as exc:
                logger.exception("on_completed_candle callback failed: %s", exc)

    def _bootstrap_historical(self) -> None:
        if not self.provider.metadata.supports_historical_candles:
            return
        try:
            limit = max(300, self.config.warmup_candles + 50)
            candles = self.provider.fetch_historical_candles(self.timeframe, limit=limit)
            if candles:
                self.candle_buffer.ingest_candles(candles)
                last = candles[-1]
                # Seed latest_tick from latest historical close only as initial reference if no live tick yet
                with self._lock:
                    if self.latest_tick is None:
                        self.latest_tick = PriceTick(
                            symbol="XAUUSD",
                            price=last.close,
                            timestamp_utc=last.timestamp_utc,
                            provider=self.provider.metadata.name,
                            volume=last.volume,
                            feed_type="historical_warmup",
                        )
                        self.previous_price = candles[-2].close if len(candles) >= 2 else last.close
                logger.info(
                    "Bootstrapped %d %s candles from %s",
                    len(candles),
                    self.timeframe,
                    self.provider.metadata.name,
                )
                if self._on_candles_bootstrapped:
                    try:
                        self._on_candles_bootstrapped()
                    except Exception as exc:
                        logger.exception("on_candles_bootstrapped callback failed: %s", exc)
                self._set_status(self.connection_status, None)
        except AuthenticationError as exc:
            self._set_status("error", str(exc))
            raise
        except Exception as exc:
            logger.warning("Historical warmup failed for %s: %s", self.provider.metadata.name, exc)
            self._set_status("reconnecting", f"Warmup retry pending: {exc}")

    def _run_loop(self) -> None:
        if not self.provider.is_configured():
            msg = (
                f"Provider '{self.provider.metadata.name}' is not configured. "
                "Set the required API key(s) in .env or select another provider."
            )
            logger.error(msg)
            self._set_status("error", msg)
            return

        backoff = 1.0
        max_backoff = 60.0

        while not self._stop_event.is_set():
            try:
                if self.candle_buffer.count(closed_only=True) < self.config.warmup_candles:
                    self._bootstrap_historical()

                if self.provider.metadata.supports_websocket and not self._ws_disabled_for_session:
                    self.active_transport = "websocket"
                    self._set_status("connecting", None)
                    self.provider.stream_ticks(
                        on_tick=self._handle_incoming_tick,
                        on_status=self._set_status,
                        stop_event=self._stop_event,
                    )
                    if not self._stop_event.is_set():
                        raise RuntimeError("WebSocket stream closed unexpectedly")
                else:
                    poll_sec = max(10.0, self.config.rest_poll_interval_seconds) if self._ws_disabled_for_session else None
                    self._run_rest_polling_loop(poll_interval_override=poll_sec)

                backoff = 1.0
            except WebSocketPlanRestrictedError as exc:
                logger.info(
                    "WebSocket unavailable for %s plan (%s); switching cleanly to REST polling.",
                    self.provider.metadata.name,
                    exc,
                )
                self._ws_disabled_for_session = True
                self.reconnect_attempts = 0
                self._set_status("connected", None)
                backoff = 1.0
            except AuthenticationError as exc:
                logger.error("Authentication failed: %s", exc)
                self._set_status("error", str(exc))
                return
            except RateLimitError as exc:
                self.reconnect_attempts += 1
                wait_sec = min(max_backoff, max(15.0, backoff * 2.0))
                logger.warning("Rate limited (%s). Backing off for %.1fs", exc, wait_sec)
                self._set_status("reconnecting", f"Rate limited: {exc}. Retrying in {wait_sec:.0f}s")
                self._stop_event.wait(wait_sec)
                backoff = min(max_backoff, backoff * 2.0)
            except Exception as exc:
                if self._stop_event.is_set():
                    break
                self.reconnect_attempts += 1
                jitter = random.uniform(0.0, 1.0)
                wait_sec = min(max_backoff, backoff + jitter)
                logger.warning("Market stream error (%s). Attempt %d in %.1fs", exc, self.reconnect_attempts, wait_sec)
                self._set_status("reconnecting", f"{exc} (retrying in {wait_sec:.1f}s)")

                # If WebSocket failed repeatedly, perform REST fallback poll while waiting
                if self.provider.metadata.supports_websocket:
                    self._rest_fallback_poll_once()

                self._stop_event.wait(wait_sec)
                backoff = min(max_backoff, backoff * 2.0)

    def _run_rest_polling_loop(self, poll_interval_override: Optional[float] = None) -> None:
        self.active_transport = "rest_polling"
        poll_interval = max(1.0, poll_interval_override or self.config.rest_poll_interval_seconds)
        last_candle_sync = 0.0

        while not self._stop_event.is_set():
            tick = self.provider.fetch_latest_price()
            if tick is not None:
                self._handle_incoming_tick(tick)
                self._set_status("connected", None)

            # Periodically sync closed candles from REST if provider supports historical candles
            now_mono = time.monotonic()
            if (
                self.provider.metadata.supports_historical_candles
                and now_mono - last_candle_sync >= max(15.0, poll_interval * 3)
            ):
                candles = self.provider.fetch_historical_candles(self.timeframe, limit=25)
                newly_closed = self.candle_buffer.ingest_candles(candles)
                last_candle_sync = now_mono
                if newly_closed and self._on_completed_candle:
                    self._on_completed_candle(newly_closed[-1])

            self._stop_event.wait(poll_interval)

    def _rest_fallback_poll_once(self) -> None:
        try:
            self.active_transport = "rest_fallback"
            tick = self.provider.fetch_latest_price()
            if tick is not None:
                self._handle_incoming_tick(tick)
        except Exception as exc:
            logger.debug("REST fallback poll failed: %s", exc)

    def _flush_loop(self) -> None:
        while not self._stop_event.is_set():
            completed = self.candle_buffer.flush_elapsed_candle()
            if completed is not None and self._on_completed_candle:
                try:
                    self._on_completed_candle(completed)
                except Exception as exc:
                    logger.exception("Completed candle callback failed during flush: %s", exc)
            self._stop_event.wait(1.0)
