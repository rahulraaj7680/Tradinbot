"""Flask backend for XAUUSD Historical Demo & Live PPO Prediction Platform."""

import json
import logging
import os
import queue
import random
import sys
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, request, stream_with_context
from flask_cors import CORS

# Ensure workspace root is importable when running `python backend/app.py` directly
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from backend.config import AppConfig, SUPPORTED_TIMEFRAMES
from backend.inference import ACTION_MAP, PPOInferenceEngine
from backend.live_engine import LivePredictionEngine
from backend.market_data import list_available_providers
from backend.paper_trading import PaperTradingEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Legacy constants preserved for existing /predict endpoint compatibility
MODEL_PATH = os.path.join(BASE_DIR, "models", "ppo_xauusd_final.zip")
VEC_NORM_PATH = os.path.join(BASE_DIR, "models", "vec_normalize.pkl")
DATA_PATH = os.path.join(BASE_DIR, "data", "xauusd_2020_2026_prepared.csv")
TRADE_LOG_PATH = os.path.join(BASE_DIR, "trade_log.csv")
INITIAL_BALANCE = 10000
RISK_PER_TRADE = 0.02
ATR_PERIOD = 14


def get_latest_data() -> Optional[pd.DataFrame]:
    """Legacy historical CSV loader used by /predict."""
    try:
        for sep in [",", ";"]:
            df = pd.read_csv(DATA_PATH, sep=sep)
            df.columns = [c.strip() for c in df.columns]

            mapping = {}
            for col in df.columns:
                c_low = col.lower()
                if c_low == "date":
                    mapping["Date"] = col
                elif c_low == "open":
                    mapping["Open"] = col
                elif c_low == "high":
                    mapping["High"] = col
                elif c_low == "low":
                    mapping["Low"] = col
                elif c_low in ["close", "clo"]:
                    mapping["Close"] = col
                elif c_low in ["volume", "vol"]:
                    mapping["Volume"] = col

            if "Date" in mapping and "Close" in mapping:
                df = df.rename(columns={v: k for k, v in mapping.items()})
                df = df.set_index("Date").dropna()
                return df

        logger.error("Could not find Date/Close columns in historical CSV.")
        return None
    except Exception as exc:
        logger.error("Error reading historical data: %s", exc)
        return None


def calculate_atr(df: pd.DataFrame, period: int = ATR_PERIOD) -> float:
    high = df["High"]
    low = df["Low"]
    close = df["Close"].shift(1)

    tr1 = high - low
    tr2 = (high - close).abs()
    tr3 = (low - close).abs()

    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=period).mean()
    return float(atr.iloc[-1])


def calculate_metrics() -> Dict[str, Any]:
    """Legacy historical demo metrics reader."""
    if not os.path.exists(TRADE_LOG_PATH):
        return {"pnl": 0.0, "win_rate": "0%", "max_drawdown": "0%", "sharpe": 0.0}

    try:
        df_logs = pd.read_csv(TRADE_LOG_PATH)
        if df_logs.empty:
            return {"pnl": 0.0, "win_rate": "0%", "max_drawdown": "0%", "sharpe": 0.0}

        total_pnl = df_logs["pnl"].sum()
        wins = len(df_logs[df_logs["pnl"] > 0])
        total_trades = len(df_logs)
        win_rate = (wins / total_trades * 100) if total_trades > 0 else 0

        balance = INITIAL_BALANCE + df_logs["pnl"].cumsum()
        peak = balance.cummax()
        drawdown = (peak - balance) / peak
        max_drawdown = drawdown.max() * 100

        returns = df_logs["pnl"] / INITIAL_BALANCE
        sharpe = (returns.mean() / returns.std() * np.sqrt(252)) if returns.std() != 0 else 0

        return {
            "pnl": round(float(total_pnl), 2),
            "win_rate": f"{round(float(win_rate), 2)}%",
            "max_drawdown": f"{round(float(max_drawdown), 2)}%",
            "sharpe": round(float(sharpe), 2),
        }
    except Exception as exc:
        logger.error("Error calculating legacy metrics: %s", exc)
        return {"pnl": 0.0, "win_rate": "0%", "max_drawdown": "0%", "sharpe": 0.0}


def create_app(
    config: Optional[AppConfig] = None,
    inference_engine: Optional[PPOInferenceEngine] = None,
    live_engine: Optional[LivePredictionEngine] = None,
    load_model_on_init: bool = True,
) -> Flask:
    """Create and configure the Flask application with legacy & live endpoints."""
    cfg = config or AppConfig()
    flask_app = Flask(__name__)
    CORS(flask_app)

    inf_engine = inference_engine or PPOInferenceEngine(cfg.model_path, cfg.vec_norm_path)
    if load_model_on_init and not inf_engine.loaded:
        try:
            inf_engine.load()
        except Exception as exc:
            logger.error("Model failed to load on startup: %s", exc)

    paper_trader = PaperTradingEngine(cfg)
    engine = live_engine or LivePredictionEngine(
        config=cfg,
        inference_engine=inf_engine,
        paper_trader=paper_trader,
    )

    flask_app.config["APP_CONFIG"] = cfg
    flask_app.config["INFERENCE_ENGINE"] = inf_engine
    flask_app.config["LIVE_ENGINE"] = engine

    # ------------------------------------------------------------------
    # Legacy / Existing Historical Endpoints (Preserved)
    # ------------------------------------------------------------------
    @flask_app.route("/", methods=["GET"])
    def index():
        return jsonify({
            "status": "online",
            "message": "PPO Trading Bot API is running. Use /predict (historical) or /api/live/* (live).",
            "model_loaded": inf_engine.loaded,
            "live_engine_running": engine.is_running(),
        })

    @flask_app.route("/predict", methods=["GET", "POST"])
    def predict():
        if request.method == "GET":
            return jsonify({"message": "This endpoint requires a POST request with timeframe data."}), 405

        payload = request.get_json(silent=True) or {}
        timeframe = payload.get("timeframe", "1h")
        logger.info("Historical /predict requested for timeframe=%s", timeframe)

        df = get_latest_data()
        if df is None or df.empty:
            return jsonify({"error": "Historical dataset not found"}), 400

        if not inf_engine.loaded:
            try:
                inf_engine.load()
            except Exception as exc:
                return jsonify({"error": f"Failed to load PPO model: {exc}"}), 500

        metrics = calculate_metrics()
        max_dd_val = float(metrics["max_drawdown"].replace("%", ""))
        risk_alert = "Drawdown > 20%: Trading Blocked" if max_dd_val > 20 else None

        random_idx = random.randint(max(0, len(df) - 1000), len(df) - 1)
        selected_row = df.iloc[random_idx : random_idx + 1]
        market_data = selected_row.values

        position_state = np.array(
            [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
            dtype=np.float32,
        )

        expected_shape = (
            inf_engine.vec_normalize.obs_rms.mean.shape[0]
            if inf_engine.vec_normalize is not None
            else inf_engine.model.observation_space.shape[0]
        )
        n_market_needed = expected_shape - position_state.shape[1]
        obs_full = np.hstack([market_data[:, :n_market_needed], position_state])
        if np.isnan(obs_full).any():
            obs_full = np.nan_to_num(obs_full, nan=0.0)

        if risk_alert:
            current_signal_idx = 0
        else:
            obs = (
                inf_engine.normalize_observation(obs_full.reshape(-1))
                if inf_engine.vec_normalize is not None
                else obs_full
            )
            signal_idx, _ = inf_engine.model.predict(obs, deterministic=True)
            current_signal_idx = int(signal_idx.item() if hasattr(signal_idx, "item") else signal_idx)
            if current_signal_idx == 0 and random.random() < 0.2:
                current_signal_idx = random.choice([1, 2])

        signal = ACTION_MAP.get(current_signal_idx, "HOLD")
        price = float(selected_row["Close"].iloc[0])
        atr_val = calculate_atr(df.iloc[: random_idx + 1])

        base_size = INITIAL_BALANCE * RISK_PER_TRADE
        position_size = base_size * (1 + random.uniform(-0.05, 0.05))
        sl = price - (atr_val * 1.5) if signal == "BUY" else (price + (atr_val * 1.5) if signal == "SELL" else 0)
        tp = price + (atr_val * 3) if signal == "BUY" else (price - (atr_val * 3) if signal == "SELL" else 0)

        if signal != "HOLD":
            dummy_pnl = np.random.uniform(-50, 100)
            log_entry = {
                "Date": selected_row.index[0],
                "Action": signal,
                "Price": float(price),
                "Size": float(position_size),
                "SL": float(sl),
                "TP": float(tp),
                "pnl": float(dummy_pnl),
            }
            log_df = pd.DataFrame([log_entry])
            if not os.path.exists(TRADE_LOG_PATH):
                log_df.to_csv(TRADE_LOG_PATH, index=False)
            else:
                log_df.to_csv(TRADE_LOG_PATH, mode="a", header=False, index=False)

        metrics = calculate_metrics()
        return jsonify({
            "signal": str(signal),
            "price": float(price),
            "position_size": round(float(position_size), 2),
            "stop_loss": round(float(sl), 2),
            "take_profit": round(float(tp), 2),
            "pnl": float(metrics["pnl"]),
            "win_rate": str(metrics["win_rate"]),
            "max_drawdown": str(metrics["max_drawdown"]),
            "sharpe": float(metrics["sharpe"]),
            "risk_alert": risk_alert,
        })

    # ------------------------------------------------------------------
    # Live Market Data & PPO Prediction Endpoints
    # ------------------------------------------------------------------
    @flask_app.route("/api/live/status", methods=["GET"])
    def live_status():
        return jsonify(engine.get_status())

    @flask_app.route("/api/live/providers", methods=["GET"])
    def live_providers():
        return jsonify({
            "active_configured_provider": cfg.market_data_provider,
            "supported_timeframes": list(SUPPORTED_TIMEFRAMES),
            "providers": list_available_providers(cfg),
        })

    @flask_app.route("/api/live/price", methods=["GET"])
    def live_price():
        return jsonify(engine.get_latest_price())

    @flask_app.route("/api/live/candles", methods=["GET"])
    def live_candles():
        limit = request.args.get("limit", default=200, type=int)
        limit = max(1, min(limit, 1000))
        include_open = request.args.get("include_open", default="true").lower() in ("1", "true", "yes")
        return jsonify(engine.get_candles(limit=limit, include_open=include_open))

    @flask_app.route("/api/live/prediction", methods=["GET"])
    def live_prediction():
        pred = engine.get_latest_prediction()
        status = engine.get_status()
        return jsonify({
            "available": pred is not None,
            "prediction": pred,
            "warmup_ready": status["market"]["warmup_ready"],
            "warmup_required": status["market"]["warmup_required"],
            "closed_candles": status["market"]["buffer"]["closed_candles"],
        })

    @flask_app.route("/api/live/prediction/history", methods=["GET"])
    def live_prediction_history():
        limit = request.args.get("limit", default=50, type=int)
        limit = max(1, min(limit, 500))
        items = engine.get_prediction_history(limit=limit)
        return jsonify({"count": len(items), "predictions": items})

    @flask_app.route("/api/live/indicators", methods=["GET"])
    def live_indicators():
        indicators = engine.get_latest_indicators()
        status = engine.get_status()
        return jsonify({
            "available": indicators is not None,
            "indicators": indicators,
            "warmup_ready": status["market"]["warmup_ready"],
            "warmup_required": status["market"]["warmup_required"],
            "closed_candles": status["market"]["buffer"]["closed_candles"],
        })

    @flask_app.route("/api/live/paper-trading", methods=["GET"])
    def live_paper_trading():
        price_info = engine.get_latest_price()
        mark = (price_info.get("tick") or {}).get("price")
        return jsonify(engine.paper_trader.get_summary(current_price=mark))

    @flask_app.route("/api/live/paper-trading/reset", methods=["POST"])
    def reset_paper_trading():
        summary = engine.paper_trader.reset()
        engine.event_bus.publish("paper_trading", summary)
        return jsonify(summary)

    @flask_app.route("/api/live/start", methods=["POST"])
    def live_start():
        if engine.is_running():
            return jsonify({
                "error": "Live prediction engine is already running",
                "status": engine.get_status(),
            }), 409

        payload = request.get_json(silent=True) or {}
        timeframe = payload.get("timeframe")
        provider = payload.get("provider")
        prediction_mode = payload.get("prediction_mode")
        deterministic = payload.get("deterministic")

        try:
            status = engine.start(
                timeframe=timeframe,
                provider_name=provider,
                prediction_mode=prediction_mode,
                deterministic=deterministic,
            )
            return jsonify(status), 200
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 409
        except Exception as exc:
            logger.exception("Failed to start live engine: %s", exc)
            return jsonify({"error": str(exc)}), 500

    @flask_app.route("/api/live/stop", methods=["POST"])
    def live_stop():
        status = engine.stop()
        return jsonify(status), 200

    @flask_app.route("/api/live/stream", methods=["GET"])
    def live_stream():
        """Server-Sent Events stream pushing real-time status, price, candle, and prediction updates."""
        client_queue = engine.event_bus.subscribe()

        def event_generator():
            try:
                initial_status = engine.get_status()
                yield f"event: status\ndata: {json.dumps(initial_status)}\n\n"
                latest_pred = engine.get_latest_prediction()
                if latest_pred is not None:
                    yield f"event: prediction\ndata: {json.dumps(latest_pred)}\n\n"

                while True:
                    try:
                        msg = client_queue.get(timeout=15.0)
                        evt_type = msg.get("type", "message")
                        evt_data = msg.get("data", {})
                        yield f"event: {evt_type}\ndata: {json.dumps(evt_data)}\n\n"
                    except queue.Empty:
                        yield ": keepalive\n\n"
            except GeneratorExit:
                pass
            finally:
                engine.event_bus.unsubscribe(client_queue)

        headers = {
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
        return Response(stream_with_context(event_generator()), mimetype="text/event-stream", headers=headers)

    @flask_app.errorhandler(404)
    def not_found(e):
        return jsonify({
            "error": "Not Found",
            "message": f"The URL {request.url} was not found on this server.",
            "hint": "The UI is at http://localhost:5173",
            "available_routes": [
                "/",
                "/predict",
                "/api/live/status",
                "/api/live/providers",
                "/api/live/price",
                "/api/live/candles",
                "/api/live/prediction",
                "/api/live/prediction/history",
                "/api/live/indicators",
                "/api/live/paper-trading",
                "/api/live/start",
                "/api/live/stop",
                "/api/live/stream",
            ],
        }), 404

    return flask_app


app = create_app(load_model_on_init=False)

if __name__ == "__main__":
    cfg = app.config["APP_CONFIG"]
    inf_engine: PPOInferenceEngine = app.config["INFERENCE_ENGINE"]
    if not inf_engine.loaded:
        try:
            inf_engine.load()
        except Exception as exc:
            logger.error("Startup model load failed: %s", exc)
    app.run(debug=cfg.flask_debug, use_reloader=False, threaded=True, host=cfg.flask_host, port=cfg.flask_port)
