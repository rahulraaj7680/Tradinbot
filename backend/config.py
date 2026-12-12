"""Central configuration for XAUUSD PPO Trading Platform."""

import os
from dataclasses import dataclass
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(BASE_DIR, ".env"))

SUPPORTED_TIMEFRAMES = ("1m", "5m", "15m", "1h")
TIMEFRAME_SECONDS = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "1h": 3600,
}


@dataclass(frozen=True)
class AppConfig:
    """Application settings loaded from environment variables."""

    # Legacy & Model paths (never overwritten by live service)
    base_dir: str = BASE_DIR
    model_path: str = os.path.join(BASE_DIR, "models", "ppo_xauusd_final.zip")
    vec_norm_path: str = os.path.join(BASE_DIR, "models", "vec_normalize.pkl")
    historical_data_path: str = os.path.join(BASE_DIR, "data", "xauusd_2020_2026_prepared.csv")
    legacy_trade_log_path: str = os.path.join(BASE_DIR, "trade_log.csv")
    live_predictions_path: str = os.path.join(BASE_DIR, "data", "live_predictions.json")
    paper_trades_path: str = os.path.join(BASE_DIR, "data", "paper_trades.json")

    # Market Data Provider
    market_data_provider: str = os.getenv("MARKET_DATA_PROVIDER", "auto").strip().lower()
    default_timeframe: str = os.getenv("DEFAULT_TIMEFRAME", "5m").strip().lower()
    candle_buffer_size: int = int(os.getenv("CANDLE_BUFFER_SIZE", "500"))
    warmup_candles: int = int(os.getenv("WARMUP_CANDLES", "210"))
    rest_poll_interval_seconds: float = float(os.getenv("REST_POLL_INTERVAL_SECONDS", "5.0"))

    # Provider Credentials
    twelvedata_api_key: str = os.getenv("TWELVEDATA_API_KEY", "").strip()
    finnhub_api_key: str = os.getenv("FINNHUB_API_KEY", "").strip()
    oanda_api_key: str = os.getenv("OANDA_API_KEY", "").strip()
    oanda_account_id: str = os.getenv("OANDA_ACCOUNT_ID", "").strip()
    oanda_env: str = os.getenv("OANDA_ENV", "practice").strip().lower()

    # Live Prediction Engine
    prediction_mode: str = os.getenv("PREDICTION_MODE", "completed_candle").strip().lower()
    deterministic_inference: bool = os.getenv("DETERMINISTIC_INFERENCE", "true").strip().lower() in ("1", "true", "yes")
    intrabar_interval_seconds: float = float(os.getenv("INTRABAR_INTERVAL_SECONDS", "5.0"))

    # Paper Trading & Risk Management
    initial_balance: float = float(os.getenv("PAPER_INITIAL_BALANCE", "10000.0"))
    max_risk_per_trade: float = float(os.getenv("PAPER_MAX_RISK_PER_TRADE", "0.01"))
    atr_sl_multiplier: float = float(os.getenv("PAPER_ATR_SL_MULTIPLIER", "2.0"))
    atr_tp_multiplier: float = float(os.getenv("PAPER_ATR_TP_MULTIPLIER", "3.0"))
    transaction_cost: float = float(os.getenv("PAPER_TRANSACTION_COST", "0.0001"))
    slippage: float = float(os.getenv("PAPER_SLIPPAGE", "0.00005"))
    max_trades_per_day: int = int(os.getenv("PAPER_MAX_TRADES_PER_DAY", "10"))
    max_drawdown_limit: float = float(os.getenv("PAPER_MAX_DRAWDOWN_LIMIT", "0.20"))

    # Server
    flask_host: str = os.getenv("FLASK_HOST", "127.0.0.1")
    flask_port: int = int(os.getenv("FLASK_PORT", "5000"))
    flask_debug: bool = os.getenv("FLASK_DEBUG", "false").strip().lower() in ("1", "true", "yes")
