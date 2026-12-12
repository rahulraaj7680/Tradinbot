"""Tests for Phase 4, 5, and 8: PPO inference, live engine deduplication, and paper trading."""

from datetime import datetime, timedelta, timezone
import numpy as np
import pytest

from backend.config import AppConfig
from backend.features import FeaturePipeline
from backend.inference import ACTION_MAP, PPOInferenceEngine
from backend.live_engine import LivePredictionEngine
from backend.market_data.models import Candle, PriceTick
from backend.paper_trading import PaperTradingEngine
from tests.mock_provider import MockMarketDataProvider, generate_synthetic_candles


def test_ppo_model_loading_normalization_and_probabilities(tmp_path):
    cfg = AppConfig()
    engine = PPOInferenceEngine(cfg.model_path, cfg.vec_norm_path)
    engine.load()

    assert engine.loaded is True
    assert engine.vec_normalize is not None
    assert engine.vec_normalize.training is False
    assert engine.vec_normalize.norm_reward is False

    # Capture running stats before inference to verify immutability
    mean_before = engine.vec_normalize.obs_rms.mean.copy()
    var_before = engine.vec_normalize.obs_rms.var.copy()
    count_before = engine.vec_normalize.obs_rms.count

    candles = generate_synthetic_candles(count=240, timeframe="5m")
    pipeline = FeaturePipeline()
    import pandas as pd
    df = pd.DataFrame(
        [{"Date": c.timestamp_utc, "Open": c.open, "High": c.high, "Low": c.low, "Close": c.close, "Volume": c.volume} for c in candles]
    ).set_index("Date")
    feats = pipeline.compute_features(df)
    raw_obs, _ = pipeline.build_observation(feats)

    result = engine.predict(raw_obs, deterministic=True)
    assert result.signal in ACTION_MAP.values()
    assert result.action_probabilities is not None
    assert set(result.action_probabilities.keys()) == {"HOLD", "BUY", "SELL"}
    assert sum(result.action_probabilities.values()) == pytest.approx(1.0, abs=1e-4)

    # Confirm VecNormalize stats were NOT mutated
    assert np.allclose(engine.vec_normalize.obs_rms.mean, mean_before)
    assert np.allclose(engine.vec_normalize.obs_rms.var, var_before)
    assert engine.vec_normalize.obs_rms.count == count_before


def test_live_engine_prevents_duplicate_candle_predictions(tmp_path):
    cfg = AppConfig(
        warmup_candles=200,
        candle_buffer_size=300,
        live_predictions_path=str(tmp_path / "preds.json"),
        paper_trades_path=str(tmp_path / "paper.json"),
    )
    inf = PPOInferenceEngine(cfg.model_path, cfg.vec_norm_path)
    inf.load()
    paper = PaperTradingEngine(cfg, persistence_path=cfg.paper_trades_path)
    live = LivePredictionEngine(
        config=cfg,
        inference_engine=inf,
        paper_trader=paper,
        predictions_path=cfg.live_predictions_path,
    )

    hist = generate_synthetic_candles(count=220, timeframe="5m")
    provider = MockMarketDataProvider(historical_candles=hist)

    try:
        live.start(timeframe="5m", provider_instance=provider)
        # Wait for background historical bootstrap + initial warmup evaluation
        import time
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and live.get_latest_prediction() is None:
            time.sleep(0.05)

        pred1 = live.get_latest_prediction()
        assert pred1 is not None
        last_candle = hist[-1]
        # Re-evaluating the exact same closed candle must be deduplicated (returns None)
        pred_dup = live._run_prediction_for_candle(last_candle, trigger="completed_candle")
        assert pred_dup is None
        assert pred1["model_version"] == "ppo_xauusd_final.zip"
        assert pred1["provider"] == "mock_test"

        # Next new completed candle should produce a prediction
        next_candle = Candle(
            timestamp_utc=last_candle.timestamp_utc + timedelta(minutes=5),
            open=last_candle.close,
            high=last_candle.close + 0.8,
            low=last_candle.close - 0.3,
            close=last_candle.close + 0.5,
            volume=120.0,
            timeframe="5m",
            provider="mock_test",
            is_closed=True,
        )
        live.market_service.candle_buffer.ingest_candles([next_candle])
        pred3 = live._run_prediction_for_candle(next_candle, trigger="completed_candle")
        assert pred3 is not None
        assert len(live.get_prediction_history()) >= 2
    finally:
        live.stop()


def test_paper_trading_pnl_sl_tp_and_metrics(tmp_path):
    cfg = AppConfig(
        initial_balance=10000.0,
        max_risk_per_trade=0.01,
        atr_sl_multiplier=2.0,
        atr_tp_multiplier=3.0,
        transaction_cost=0.0001,
        slippage=0.00005,
        max_trades_per_day=10,
        max_drawdown_limit=0.20,
    )
    pt = PaperTradingEngine(cfg, persistence_path=str(tmp_path / "paper.json"))
    t0 = datetime(2026, 6, 1, 10, 0, tzinfo=timezone.utc)

    # Open virtual LONG at 2650 with ATR=2.0 -> SL=2646, TP=2656
    open_evt = pt.on_signal("BUY", price=2650.0, atr=2.0, timestamp_utc=t0)
    assert open_evt is not None
    assert open_evt["event"] == "OPEN"
    assert pt.position == 1
    assert pt.stop_loss == pytest.approx(2646.0)
    assert pt.take_profit == pytest.approx(2656.0)

    # Unrealized P&L when price rises to 2653
    summary_mid = pt.get_summary(current_price=2653.0)
    assert summary_mid["unrealized_pnl"] > 0

    # Hit Take Profit at 2656.5
    close_evt = pt.on_market_price(price=2656.5, timestamp_utc=t0 + timedelta(minutes=5), high=2657.0, low=2652.0)
    assert close_evt is not None
    assert close_evt["event"] == "CLOSE"
    assert close_evt["reason"] == "take_profit"
    assert close_evt["net_pnl"] > 0

    summary_end = pt.get_summary()
    assert summary_end["total_trades"] == 1
    assert summary_end["win_rate_pct"] == 100.0
    assert summary_end["realized_pnl"] > 0

    # Reset clears state cleanly
    reset_summary = pt.reset()
    assert reset_summary["total_trades"] == 0
    assert reset_summary["balance"] == 10000.0
