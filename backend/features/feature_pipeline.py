"""Causal live feature engineering pipeline matching XAUUSDTradingEnv exactly."""

from typing import Any, Dict, Optional, Tuple
import numpy as np
import pandas as pd

# Exact 41 market features in the exact order produced by XAUUSDTradingEnv._define_feature_groups()
MARKET_FEATURE_ORDER = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "volatility_1m",
    "RSI_14",
    "RSI_21",
    "EMA_9",
    "EMA_20",
    "EMA_50",
    "EMA_200",
    "MACD",
    "MACD_Signal",
    "MACD_Histogram",
    "ATR",
    "BB_Upper",
    "BB_Middle",
    "BB_Lower",
    "BB_Width",
    "volatility_5",
    "volatility_10",
    "volatility_20",
    "momentum_1m",
    "volume_1m",
    "Close_15m",
    "Close_1h",
    "trend_15m",
    "trend_1h",
    "returns",
    "log_returns",
    "hl_ratio",
    "co_ratio",
    "volume_ratio",
    "hour",
    "hour_sin",
    "hour_cos",
    "day_of_week",
    "day_sin",
    "day_cos",
    "session",
]

POSITION_FEATURE_NAMES = [
    "rel_balance",
    "position",
    "rel_entry_price",
    "rel_unrealized_pnl",
    "rel_position_size",
    "rel_stop_loss",
    "trades_today_ratio",
]

TOTAL_OBSERVATION_DIM = len(MARKET_FEATURE_ORDER) + len(POSITION_FEATURE_NAMES)  # 48


def _compute_sma_rsi(close: pd.Series, period: int) -> pd.Series:
    """Compute SMA-based RSI matching data/xauusd_2020_2026_prepared.csv."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()

    rsi = pd.Series(np.nan, index=close.index, dtype=np.float64)
    zero_both = (avg_gain == 0.0) & (avg_loss == 0.0)
    zero_loss = (avg_loss == 0.0) & (avg_gain > 0.0)
    valid = avg_gain.notna() & avg_loss.notna() & (~zero_both) & (~zero_loss)

    rsi.loc[zero_both] = 50.0
    rsi.loc[zero_loss] = 100.0
    rs = avg_gain.loc[valid] / avg_loss.loc[valid]
    rsi.loc[valid] = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def _causal_higher_timeframe_close(close_series: pd.Series, freq: str) -> pd.Series:
    """Compute strictly causal higher-timeframe close (latest completed bucket only).

    No future-data leakage: during an active higher-timeframe bucket [T, T+freq),
    returns the Close of the most recently completed bucket ending at T.
    """
    if close_series.empty:
        return pd.Series(dtype=np.float64, index=close_series.index)

    resampled_close = close_series.resample(freq, closed="left", label="left").last().dropna()
    prev_completed = resampled_close.shift(1)

    bucket_starts = close_series.index.floor(freq)
    mapped = prev_completed.reindex(bucket_starts)
    mapped.index = close_series.index
    # For the initial warmup bucket before the first completed HTF bar exists,
    # fall back to the causal expanding first close (no lookahead).
    if mapped.isna().any():
        mapped = mapped.ffill().fillna(float(close_series.iloc[0]))
    return mapped.astype(np.float64)


class FeaturePipeline:
    """Computes live technical indicators and 48-dim PPO observations."""

    MIN_REQUIRED_CANDLES = 200  # Required for EMA_200 and full indicator stability

    def compute_features(
        self,
        ohlcv_df: pd.DataFrame,
        one_min_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Compute all 41 market features causally from OHLCV candles.

        Args:
            ohlcv_df: UTC-indexed DataFrame with columns Open, High, Low, Close, Volume.
            one_min_df: Optional UTC-indexed 1m sub-candles for 1m volatility/momentum.
        """
        if ohlcv_df is None or ohlcv_df.empty:
            raise ValueError("Input OHLCV DataFrame is empty")

        required = ["Open", "High", "Low", "Close", "Volume"]
        missing = [c for c in required if c not in ohlcv_df.columns]
        if missing:
            raise ValueError(f"OHLCV DataFrame missing columns: {missing}")

        df = ohlcv_df[required].copy().sort_index()
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index, utc=True)
        elif df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        else:
            df.index = df.index.tz_convert("UTC")

        for col in required:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float64)

        close = df["Close"]
        high = df["High"]
        low = df["Low"]
        open_ = df["Open"]
        volume = df["Volume"].fillna(0.0)

        # Returns & Price Action
        df["returns"] = close.pct_change()
        prev_close = close.shift(1)
        df["log_returns"] = np.log(close / prev_close.replace(0.0, np.nan))
        df["hl_ratio"] = (high - low) / close.replace(0.0, np.nan)
        df["co_ratio"] = (close - open_) / open_.replace(0.0, np.nan)

        # Rolling Volatility
        df["volatility_5"] = df["returns"].rolling(window=5, min_periods=5).std(ddof=1)
        df["volatility_10"] = df["returns"].rolling(window=10, min_periods=10).std(ddof=1)
        df["volatility_20"] = df["returns"].rolling(window=20, min_periods=20).std(ddof=1)

        # 1m derived features (using 1m sub-candles when supplied, else bar-level causal equivalents)
        df["volatility_1m"] = (high - low).astype(np.float64)
        df["momentum_1m"] = df["returns"].astype(np.float64)
        df["volume_1m"] = volume.astype(np.float64)

        if one_min_df is not None and not one_min_df.empty and len(df) >= 2:
            sub = one_min_df.copy().sort_index()
            if sub.index.tz is None:
                sub.index = sub.index.tz_localize("UTC")
            else:
                sub.index = sub.index.tz_convert("UTC")
            sub_hl = (sub["High"] - sub["Low"]).astype(np.float64)
            sub_ret = sub["Close"].pct_change().astype(np.float64)

            inferred_delta = df.index.to_series().diff().median()
            if pd.notna(inferred_delta) and inferred_delta > pd.Timedelta(minutes=1):
                tf_sec = int(inferred_delta.total_seconds())
                freq_str = f"{tf_sec}s"
                vol_agg = sub_hl.resample(freq_str, closed="left", label="left").mean()
                mom_agg = sub_ret.resample(freq_str, closed="left", label="left").last()
                common_vol = vol_agg.reindex(df.index)
                common_mom = mom_agg.reindex(df.index)
                df.loc[common_vol.notna(), "volatility_1m"] = common_vol.loc[common_vol.notna()]
                df.loc[common_mom.notna(), "momentum_1m"] = common_mom.loc[common_mom.notna()]

        # Technical Indicators (exact formulas from historical pipeline)
        df["RSI_14"] = _compute_sma_rsi(close, 14)
        df["RSI_21"] = _compute_sma_rsi(close, 21)

        df["EMA_9"] = close.ewm(span=9, adjust=False).mean()
        df["EMA_20"] = close.ewm(span=20, adjust=False).mean()
        df["EMA_50"] = close.ewm(span=50, adjust=False).mean()
        df["EMA_200"] = close.ewm(span=200, adjust=False).mean()

        ema_12 = close.ewm(span=12, adjust=False).mean()
        ema_26 = close.ewm(span=26, adjust=False).mean()
        df["MACD"] = ema_12 - ema_26
        df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
        df["MACD_Histogram"] = df["MACD"] - df["MACD_Signal"]

        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        df["ATR"] = true_range.rolling(window=14, min_periods=14).mean()

        df["BB_Middle"] = close.rolling(window=20, min_periods=20).mean()
        bb_std = close.rolling(window=20, min_periods=20).std(ddof=1)
        df["BB_Upper"] = df["BB_Middle"] + 2.0 * bb_std
        df["BB_Lower"] = df["BB_Middle"] - 2.0 * bb_std
        df["BB_Width"] = (df["BB_Upper"] - df["BB_Lower"]) / df["BB_Middle"].replace(0.0, np.nan)

        # Volume statistics (handles volume-less FX quotes safely)
        df["volume_ma_20"] = volume.rolling(window=20, min_periods=1).mean()
        vol_ratio = pd.Series(1.0, index=df.index, dtype=np.float64)
        nonzero_ma = df["volume_ma_20"] > 0.0
        vol_ratio.loc[nonzero_ma] = volume.loc[nonzero_ma] / df.loc[nonzero_ma, "volume_ma_20"]
        df["volume_ratio"] = vol_ratio

        # Multi-timeframe causal close & trend features
        df["Close_15m"] = _causal_higher_timeframe_close(close, "15min")
        df["Close_1h"] = _causal_higher_timeframe_close(close, "1h")
        df["trend_15m"] = (close > df["Close_15m"]).astype(np.float64)
        df["trend_1h"] = (close > df["Close_1h"]).astype(np.float64)

        # Time & Trading Session features (UTC)
        hours = df.index.hour.astype(np.float64)
        dow = df.index.day_of_week.astype(np.float64)
        df["hour"] = hours
        df["hour_sin"] = np.sin(2.0 * np.pi * hours / 24.0)
        df["hour_cos"] = np.cos(2.0 * np.pi * hours / 24.0)
        df["day_of_week"] = dow
        df["day_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
        df["day_cos"] = np.cos(2.0 * np.pi * dow / 7.0)

        # Session: 0=Asian (00-07 UTC), 1=London (08-15 UTC), 2=NY (16-23 UTC)
        session = np.where(hours < 8.0, 0.0, np.where(hours < 16.0, 1.0, 2.0))
        df["session"] = session.astype(np.float64)

        return df

    def build_observation(
        self,
        features_df: pd.DataFrame,
        position_state: Optional[np.ndarray] = None,
        row_index: int = -1,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Construct the exact 48-dimensional observation expected by XAUUSDTradingEnv & PPO."""
        if features_df is None or features_df.empty:
            raise ValueError("Features DataFrame is empty")

        row = features_df.iloc[row_index]

        market_values = []
        for col in MARKET_FEATURE_ORDER:
            val = float(row[col])
            if not np.isfinite(val):
                raise ValueError(f"Non-finite value '{val}' for feature '{col}' at {features_df.index[row_index]}")
            market_values.append(val)

        market_arr = np.array(market_values, dtype=np.float32)
        # Exact match to XAUUSDTradingEnv._normalize_features()
        market_arr = np.clip(market_arr, -5.0, 5.0)

        if position_state is None:
            pos_arr = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        else:
            pos_arr = np.asarray(position_state, dtype=np.float32).reshape(-1)
            if pos_arr.shape[0] != len(POSITION_FEATURE_NAMES):
                raise ValueError(
                    f"Expected {len(POSITION_FEATURE_NAMES)} position features, got {pos_arr.shape[0]}"
                )
            if not np.isfinite(pos_arr).all():
                raise ValueError("Non-finite values in position_state")

        obs = np.concatenate([market_arr, pos_arr]).astype(np.float32)
        obs = np.clip(obs, -10.0, 10.0)

        snapshot = self.extract_indicator_snapshot(row, features_df.index[row_index])
        return obs, snapshot

    @staticmethod
    def extract_indicator_snapshot(row: pd.Series, timestamp_utc: Any) -> Dict[str, Any]:
        """Return clean human-readable technical indicator values for API/UI display."""
        def _clean(name: str, digits: int = 4) -> Optional[float]:
            val = row.get(name)
            if val is None or not np.isfinite(val):
                return None
            return round(float(val), digits)

        session_code = int(row.get("session", 0))
        session_name = {0: "Asian (UTC 00-07)", 1: "London (UTC 08-15)", 2: "New York (UTC 16-23)"}.get(
            session_code, "Unknown"
        )
        return {
            "timestamp_utc": pd.Timestamp(timestamp_utc).tz_convert("UTC").isoformat()
            if pd.Timestamp(timestamp_utc).tzinfo
            else pd.Timestamp(timestamp_utc).tz_localize("UTC").isoformat(),
            "open": _clean("Open", 2),
            "high": _clean("High", 2),
            "low": _clean("Low", 2),
            "close": _clean("Close", 2),
            "volume": _clean("Volume", 2),
            "rsi_14": _clean("RSI_14", 2),
            "rsi_21": _clean("RSI_21", 2),
            "ema_9": _clean("EMA_9", 2),
            "ema_20": _clean("EMA_20", 2),
            "ema_50": _clean("EMA_50", 2),
            "ema_200": _clean("EMA_200", 2),
            "macd": _clean("MACD", 4),
            "macd_signal": _clean("MACD_Signal", 4),
            "macd_histogram": _clean("MACD_Histogram", 4),
            "atr": _clean("ATR", 4),
            "bb_upper": _clean("BB_Upper", 2),
            "bb_middle": _clean("BB_Middle", 2),
            "bb_lower": _clean("BB_Lower", 2),
            "bb_width": _clean("BB_Width", 6),
            "volatility_5": _clean("volatility_5", 6),
            "volatility_10": _clean("volatility_10", 6),
            "volatility_20": _clean("volatility_20", 6),
            "momentum_1m": _clean("momentum_1m", 6),
            "returns": _clean("returns", 6),
            "log_returns": _clean("log_returns", 6),
            "close_15m": _clean("Close_15m", 2),
            "close_1h": _clean("Close_1h", 2),
            "trend_15m": _clean("trend_15m", 0),
            "trend_1h": _clean("trend_1h", 0),
            "session": session_code,
            "session_name": session_name,
        }
