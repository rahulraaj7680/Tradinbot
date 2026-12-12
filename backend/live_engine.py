"""Real-Time XAUUSD Prediction Engine orchestrating data, features, PPO, paper trading, and SSE."""

from datetime import datetime, timezone
import json
import logging
import os
import queue
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from backend.config import AppConfig, SUPPORTED_TIMEFRAMES
from backend.features import FeaturePipeline
from backend.inference import PPOInferenceEngine
from backend.market_data import (
    BaseMarketDataProvider,
    Candle,
    MarketDataService,
    PriceTick,
    create_provider,
)
from backend.paper_trading import PaperTradingEngine

logger = logging.getLogger(__name__)


class SSEEventBus:
    """Thread-safe publish-subscribe bus for Server-Sent Events (SSE)."""

    def __init__(self, max_queue_size: int = 100) -> None:
        self._lock = threading.Lock()
        self._subscribers: List[queue.Queue] = []
        self._max_queue_size = max_queue_size

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=self._max_queue_size)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def publish(self, event_type: str, payload: Dict[str, Any]) -> None:
        message = {"type": event_type, "data": payload, "ts_utc": datetime.now(timezone.utc).isoformat()}
        with self._lock:
            subscribers = list(self._subscribers)
        for q in subscribers:
            try:
                q.put_nowait(message)
            except queue.Full:
                # Drop oldest message so slow consumers never block producers
                try:
                    q.get_nowait()
                    q.put_nowait(message)
                except Exception:
                    pass


class LivePredictionEngine:
    """Coordinates live ingestion, causal feature engineering, PPO inference, and paper trading."""

    def __init__(
        self,
        config: AppConfig,
        inference_engine: PPOInferenceEngine,
        paper_trader: Optional[PaperTradingEngine] = None,
        feature_pipeline: Optional[FeaturePipeline] = None,
        predictions_path: Optional[str] = None,
    ) -> None:
        self.config = config
        self.inference_engine = inference_engine
        self.paper_trader = paper_trader or PaperTradingEngine(config)
        self.feature_pipeline = feature_pipeline or FeaturePipeline()
        self.predictions_path = predictions_path if predictions_path is not None else config.live_predictions_path
        self.event_bus = SSEEventBus()

        self._lock = threading.RLock()
        self.market_service: Optional[MarketDataService] = None
        self.timeframe: str = config.default_timeframe
        self.provider_name: str = config.market_data_provider
        self.prediction_mode: str = config.prediction_mode
        self.deterministic: bool = config.deterministic_inference

        self._last_predicted_candle_key: Optional[Tuple[str, str]] = None
        self._last_intrabar_eval_mono: float = 0.0
        self._last_price_sse_mono: float = 0.0
        self._last_indicators: Optional[Dict[str, Any]] = None
        self._latest_prediction: Optional[Dict[str, Any]] = None
        self._prediction_history: List[Dict[str, Any]] = []
        self._load_history()

    def is_running(self) -> bool:
        with self._lock:
            return self.market_service is not None and self.market_service.is_running()

    def start(
        self,
        timeframe: Optional[str] = None,
        provider_name: Optional[str] = None,
        prediction_mode: Optional[str] = None,
        deterministic: Optional[bool] = None,
        provider_instance: Optional[BaseMarketDataProvider] = None,
    ) -> Dict[str, Any]:
        """Start the live ingestion and prediction service (single instance only)."""
        with self._lock:
            if self.is_running():
                raise RuntimeError("Live prediction engine is already running. Stop it before restarting.")

            if not self.inference_engine.loaded:
                self.inference_engine.load()

            tf = (timeframe or self.timeframe or self.config.default_timeframe).strip().lower()
            if tf not in SUPPORTED_TIMEFRAMES:
                raise ValueError(f"Unsupported timeframe '{tf}'. Must be one of {SUPPORTED_TIMEFRAMES}")

            mode = (prediction_mode or self.prediction_mode or "completed_candle").strip().lower()
            if mode not in ("completed_candle", "intrabar"):
                raise ValueError("prediction_mode must be 'completed_candle' or 'intrabar'")

            self.timeframe = tf
            self.provider_name = (provider_name or self.provider_name or self.config.market_data_provider).strip().lower()
            self.prediction_mode = mode
            if deterministic is not None:
                self.deterministic = bool(deterministic)

            provider = provider_instance or create_provider(self.provider_name, self.config)
            self.market_service = MarketDataService(
                config=self.config,
                provider=provider,
                timeframe=self.timeframe,
                on_tick=self._on_tick,
                on_completed_candle=self._on_completed_candle,
                on_status_change=self._on_status_change,
                on_candles_bootstrapped=self._on_candles_bootstrapped,
            )
            self.market_service.start()

        # Run an initial evaluation once historical warmup completes if candles are ready
        threading.Thread(target=self._evaluate_initial_warmup, name="InitialWarmupEval", daemon=True).start()
        return self.get_status()

    def stop(self) -> Dict[str, Any]:
        """Stop the live ingestion and prediction service."""
        with self._lock:
            svc = self.market_service
        if svc is not None:
            svc.stop()
        with self._lock:
            status = self.get_status()
        self.event_bus.publish("status", status)
        return status

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            market_status = (
                self.market_service.get_status()
                if self.market_service is not None
                else {
                    "running": False,
                    "connection_status": "disconnected",
                    "active_transport": "none",
                    "timeframe": self.timeframe,
                    "provider": None,
                    "last_error": None,
                    "reconnect_attempts": 0,
                    "started_at_utc": None,
                    "last_tick_at_utc": None,
                    "latest_tick": None,
                    "price_delta": None,
                    "price_delta_pct": None,
                    "buffer": {
                        "total_candles": 0,
                        "closed_candles": 0,
                        "duplicate_count": 0,
                        "gap_count": 0,
                        "invalid_count": 0,
                    },
                    "warmup_required": self.config.warmup_candles,
                    "warmup_ready": False,
                }
            )
            return {
                "engine_running": self.is_running(),
                "timeframe": self.timeframe,
                "configured_provider": self.provider_name,
                "prediction_mode": self.prediction_mode,
                "deterministic": self.deterministic,
                "market": market_status,
                "model": self.inference_engine.get_status(),
                "latest_prediction_at_utc": self._latest_prediction.get("timestamp_utc")
                if self._latest_prediction
                else None,
                "total_predictions": len(self._prediction_history),
                "paper_trading": self.paper_trader.get_summary(
                    current_price=(market_status.get("latest_tick") or {}).get("price")
                ),
            }

    def get_latest_price(self) -> Dict[str, Any]:
        with self._lock:
            if self.market_service is None:
                return {"available": False, "tick": None, "price_delta": None, "price_delta_pct": None}
            st = self.market_service.get_status()
            return {
                "available": st["latest_tick"] is not None,
                "tick": st["latest_tick"],
                "price_delta": st["price_delta"],
                "price_delta_pct": st["price_delta_pct"],
                "connection_status": st["connection_status"],
                "provider": st["provider"],
            }

    def get_candles(self, limit: int = 200, include_open: bool = True) -> Dict[str, Any]:
        with self._lock:
            if self.market_service is None:
                return {"timeframe": self.timeframe, "count": 0, "candles": []}
            candles = self.market_service.candle_buffer.get_candles(include_open=include_open, limit=limit)
            return {
                "timeframe": self.timeframe,
                "count": len(candles),
                "candles": [c.to_dict() for c in candles],
            }

    def get_latest_indicators(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._last_indicators

    def get_latest_prediction(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._latest_prediction

    def get_prediction_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            return list(reversed(self._prediction_history[-limit:]))

    def _evaluate_initial_warmup(self) -> None:
        # Wait briefly for historical bootstrap to finish
        for _ in range(20):
            if not self.is_running():
                return
            with self._lock:
                svc = self.market_service
            if svc and svc.candle_buffer.count(closed_only=True) >= self.feature_pipeline.MIN_REQUIRED_CANDLES:
                closed = svc.candle_buffer.get_candles(include_open=False, limit=1)
                if closed:
                    self._run_prediction_for_candle(closed[-1], trigger="initial_warmup")
                return
            time.sleep(0.5)

    def _on_status_change(self, status_payload: Dict[str, Any]) -> None:
        self.event_bus.publish("status", self.get_status())

    def _on_candles_bootstrapped(self) -> None:
        self.event_bus.publish("candles_bootstrap", self.get_candles(limit=250))

    def _on_tick(self, tick: PriceTick, active_candle: Candle) -> None:
        # Check paper trader SL/TP on every live price tick
        trade_event = self.paper_trader.on_market_price(
            price=tick.price,
            timestamp_utc=tick.timestamp_utc,
            high=active_candle.high,
            low=active_candle.low,
        )
        if trade_event is not None:
            self.event_bus.publish("paper_trading", self.paper_trader.get_summary(current_price=tick.price))

        now_mono = time.monotonic()
        if now_mono - self._last_price_sse_mono >= 0.4:
            self._last_price_sse_mono = now_mono
            self.event_bus.publish("price", self.get_latest_price())
            self.event_bus.publish("candle", active_candle.to_dict())

        if (
            self.prediction_mode == "intrabar"
            and now_mono - self._last_intrabar_eval_mono >= max(1.0, self.config.intrabar_interval_seconds)
        ):
            self._last_intrabar_eval_mono = now_mono
            self._run_prediction_for_candle(active_candle, trigger="intrabar")

    def _on_completed_candle(self, completed_candle: Candle) -> None:
        self.event_bus.publish("candle", completed_candle.to_dict())
        self._run_prediction_for_candle(completed_candle, trigger="completed_candle")

    def _run_prediction_for_candle(self, candle: Candle, trigger: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            svc = self.market_service
            if svc is None:
                return None

            candle_key = (self.timeframe, candle.timestamp_utc.isoformat())
            if trigger != "intrabar" and self._last_predicted_candle_key == candle_key:
                # Prevent duplicate predictions for the same completed candle
                return None

            include_open = trigger == "intrabar"
            ohlcv_df = svc.candle_buffer.get_dataframe(include_open=include_open)
            if len(ohlcv_df) < self.feature_pipeline.MIN_REQUIRED_CANDLES:
                # Update status so frontend knows warmup progress
                return None

            one_min_df = svc.candle_buffer.get_one_minute_dataframe()
            try:
                features_df = self.feature_pipeline.compute_features(ohlcv_df, one_min_df=one_min_df)
                current_close = float(features_df["Close"].iloc[-1])
                pos_state = self.paper_trader.get_position_state(current_close)
                obs, indicator_snapshot = self.feature_pipeline.build_observation(
                    features_df,
                    position_state=pos_state,
                    row_index=-1,
                )
                inference_res = self.inference_engine.predict(obs, deterministic=self.deterministic)
            except Exception as exc:
                logger.warning("Live prediction skipped (%s): %s", trigger, exc)
                return None

            atr_val = float(indicator_snapshot.get("atr") or 0.0)
            # Only actuate paper trades on completed candle predictions (or intrabar if configured)
            paper_event = self.paper_trader.on_signal(
                signal=inference_res.signal,
                price=current_close,
                atr=atr_val,
                timestamp_utc=candle.timestamp_utc,
            )

            meta = svc.provider.metadata
            prediction_record = {
                "id": len(self._prediction_history) + 1,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "candle_timestamp_utc": candle.timestamp_utc.isoformat(),
                "timeframe": self.timeframe,
                "price": round(current_close, 4),
                "signal": inference_res.signal,
                "action_id": inference_res.action_id,
                "action_probabilities": inference_res.action_probabilities,
                "chosen_probability": inference_res.chosen_probability,
                "deterministic": inference_res.deterministic,
                "prediction_mode": trigger,
                "model_version": inference_res.model_version,
                "vec_normalize_applied": inference_res.vec_normalize_applied,
                "provider": meta.name,
                "provider_display_name": meta.display_name,
                "feed_type": meta.feed_type,
                "atr": round(atr_val, 4),
                "indicators": indicator_snapshot,
                "paper_trade_event": paper_event,
            }

            if trigger != "intrabar":
                self._last_predicted_candle_key = candle_key

            self._last_indicators = indicator_snapshot
            self._latest_prediction = prediction_record
            self._prediction_history.append(prediction_record)
            if len(self._prediction_history) > 500:
                self._prediction_history = self._prediction_history[-500:]
            self._save_history()

        self.event_bus.publish("prediction", prediction_record)
        self.event_bus.publish("paper_trading", self.paper_trader.get_summary(current_price=current_close))
        return prediction_record

    def _save_history(self) -> None:
        if not self.predictions_path:
            return
        try:
            os.makedirs(os.path.dirname(self.predictions_path), exist_ok=True)
            tmp_path = f"{self.predictions_path}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(self._prediction_history[-200:], f, indent=2)
            os.replace(tmp_path, self.predictions_path)
        except Exception as exc:
            logger.warning("Failed to persist prediction history: %s", exc)

    def _load_history(self) -> None:
        if not self.predictions_path or not os.path.exists(self.predictions_path):
            return
        try:
            with open(self.predictions_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                self._prediction_history = data[-200:]
                if self._prediction_history:
                    self._latest_prediction = self._prediction_history[-1]
                    self._last_indicators = self._latest_prediction.get("indicators")
        except Exception as exc:
            logger.warning("Failed to load prediction history: %s", exc)
