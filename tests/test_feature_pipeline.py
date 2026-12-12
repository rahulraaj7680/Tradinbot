"""Tests for Phase 3: Feature ordering, dimensions, causal MTF, and historical parity."""

import os
import numpy as np
import pandas as pd
import pytest

from backend.config import BASE_DIR
from backend.features import FeaturePipeline, MARKET_FEATURE_ORDER, TOTAL_OBSERVATION_DIM
from env.gold_trading_env import XAUUSDTradingEnv


def test_feature_order_matches_training_environment():
    csv_path = os.path.join(BASE_DIR, "data", "xauusd_2020_2026_prepared.csv")
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True).dropna().iloc[:400]
    env = XAUUSDTradingEnv(df)

    assert env.market_features == MARKET_FEATURE_ORDER
    assert len(MARKET_FEATURE_ORDER) == 41
    assert env.observation_space.shape == (TOTAL_OBSERVATION_DIM,)
    assert TOTAL_OBSERVATION_DIM == 48


def test_live_features_match_historical_pipeline_and_no_leakage():
    csv_path = os.path.join(BASE_DIR, "data", "xauusd_2020_2026_prepared.csv")
    hist = pd.read_csv(csv_path, index_col=0, parse_dates=True).dropna()
    hist.index = hist.index.tz_localize("UTC")

    sample = hist.iloc[:600]
    ohlcv = sample[["Open", "High", "Low", "Close", "Volume"]].copy()

    pipeline = FeaturePipeline()
    live_df = pipeline.compute_features(ohlcv)

    # Compare non-MTF indicators on converged rows (300..600)
    exact_cols = [
        "RSI_14", "RSI_21", "EMA_9", "EMA_20", "EMA_50",
        "MACD", "MACD_Signal", "MACD_Histogram", "ATR",
        "BB_Upper", "BB_Middle", "BB_Lower", "BB_Width",
        "returns", "log_returns", "hl_ratio", "co_ratio",
        "volatility_5", "volatility_10", "volatility_20",
        "volume_ratio", "hour", "hour_sin", "hour_cos",
        "day_of_week", "day_sin", "day_cos", "session",
    ]
    for col in exact_cols:
        max_err = (sample[col].iloc[300:] - live_df[col].iloc[300:]).abs().max()
        assert max_err < 1e-4, f"Mismatch in {col}: max_err={max_err}"

    # Verify strict causality: perturbing future candles must NOT alter earlier features
    perturbed = ohlcv.copy()
    perturbed.iloc[450:, perturbed.columns.get_loc("Close")] *= 1.25
    perturbed.iloc[450:, perturbed.columns.get_loc("High")] *= 1.25
    perturbed_df = pipeline.compute_features(perturbed)

    for col in MARKET_FEATURE_ORDER:
        diff_before = (live_df[col].iloc[:450] - perturbed_df[col].iloc[:450]).abs().max()
        assert diff_before == pytest.approx(0.0, abs=1e-12), f"Future leakage detected in {col}"

    # Observation construction parity with XAUUSDTradingEnv
    obs_live, snapshot = pipeline.build_observation(live_df, row_index=-1)
    assert obs_live.shape == (48,)
    assert obs_live.dtype == np.float32
    assert np.isfinite(obs_live).all()
    assert snapshot["rsi_14"] is not None


def test_zero_volume_feed_produces_finite_observations():
    dates = pd.date_range("2026-06-01", periods=250, freq="5min", tz="UTC")
    closes = 2650.0 + np.sin(np.arange(250) / 10.0) * 5.0
    df = pd.DataFrame(
        {
            "Open": closes - 0.2,
            "High": closes + 0.5,
            "Low": closes - 0.5,
            "Close": closes,
            "Volume": np.zeros(250),
        },
        index=dates,
    )
    pipeline = FeaturePipeline()
    feats = pipeline.compute_features(df)
    obs, _ = pipeline.build_observation(feats)
    assert np.isfinite(obs).all()
    assert feats["volume_ratio"].iloc[-1] == pytest.approx(1.0)
