"""PPO Model Inference Engine for live XAUUSD predictions."""

from dataclasses import dataclass, asdict
import logging
import os
import pickle
import threading
from typing import Any, Dict, Optional

import numpy as np
import torch as th
from stable_baselines3 import PPO

from backend.features.feature_pipeline import TOTAL_OBSERVATION_DIM

logger = logging.getLogger(__name__)

# Exact action mapping from env/gold_trading_env.py (Actions IntEnum)
ACTION_MAP = {
    0: "HOLD",
    1: "BUY",
    2: "SELL",
}


@dataclass(frozen=True)
class InferenceResult:
    """Output from the trained PPO policy network."""

    action_id: int
    signal: str
    action_probabilities: Optional[Dict[str, float]]
    chosen_probability: Optional[float]
    deterministic: bool
    model_version: str
    vec_normalize_applied: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PPOInferenceEngine:
    """Thread-safe inference wrapper around the pre-trained PPO model and VecNormalize stats."""

    def __init__(self, model_path: str, vec_norm_path: str) -> None:
        self.model_path = model_path
        self.vec_norm_path = vec_norm_path
        self.model_version = os.path.basename(model_path)

        self._lock = threading.RLock()
        self.model: Optional[PPO] = None
        self.vec_normalize: Any = None
        self.load_error: Optional[str] = None
        self.loaded: bool = False

    def load(self) -> None:
        """Load the trained PPO model and VecNormalize stats in strict read-only inference mode."""
        with self._lock:
            try:
                if not os.path.exists(self.model_path):
                    raise FileNotFoundError(f"PPO model file not found: {self.model_path}")

                model = PPO.load(self.model_path, device="cpu")
                model.policy.set_training_mode(False)

                obs_shape = getattr(model.observation_space, "shape", None)
                if obs_shape != (TOTAL_OBSERVATION_DIM,):
                    raise ValueError(
                        f"Model observation space mismatch: expected ({TOTAL_OBSERVATION_DIM},), got {obs_shape}"
                    )
                action_n = getattr(model.action_space, "n", None)
                if action_n != len(ACTION_MAP):
                    raise ValueError(
                        f"Model action space mismatch: expected Discrete({len(ACTION_MAP)}), got {model.action_space}"
                    )

                vec_norm = None
                if os.path.exists(self.vec_norm_path):
                    with open(self.vec_norm_path, "rb") as f:
                        vec_norm = pickle.load(f)
                    # Freeze running normalization statistics during inference
                    vec_norm.training = False
                    vec_norm.norm_reward = False
                    rms_shape = vec_norm.obs_rms.mean.shape
                    if rms_shape != (TOTAL_OBSERVATION_DIM,):
                        raise ValueError(
                            f"VecNormalize obs_rms shape mismatch: expected ({TOTAL_OBSERVATION_DIM},), got {rms_shape}"
                        )
                else:
                    logger.warning("VecNormalize stats not found at %s; using unnormalized observations", self.vec_norm_path)

                self.model = model
                self.vec_normalize = vec_norm
                self.loaded = True
                self.load_error = None
                logger.info(
                    "PPO model '%s' loaded successfully (VecNormalize=%s, obs_dim=%d, actions=%d)",
                    self.model_version,
                    self.vec_normalize is not None,
                    TOTAL_OBSERVATION_DIM,
                    action_n,
                )
            except Exception as exc:
                self.model = None
                self.vec_normalize = None
                self.loaded = False
                self.load_error = str(exc)
                logger.exception("Failed to load PPO model: %s", exc)
                raise

    def normalize_observation(self, raw_obs: np.ndarray) -> np.ndarray:
        """Apply frozen VecNormalize observation normalization matching training."""
        obs = np.asarray(raw_obs, dtype=np.float32).reshape(1, -1)
        if obs.shape != (1, TOTAL_OBSERVATION_DIM):
            raise ValueError(f"Expected observation shape ({TOTAL_OBSERVATION_DIM},), got {raw_obs.shape}")
        if not np.isfinite(obs).all():
            raise ValueError("Observation contains NaN or Inf values")

        if self.vec_normalize is not None:
            # Ensure training stays False so running mean/var never drift in production
            self.vec_normalize.training = False
            norm_obs = self.vec_normalize.normalize_obs(obs)
            return np.asarray(norm_obs, dtype=np.float32)
        return obs

    def predict(self, raw_obs: np.ndarray, deterministic: bool = True) -> InferenceResult:
        """Run PPO inference and extract genuine policy action probabilities."""
        with self._lock:
            if not self.loaded or self.model is None:
                raise RuntimeError(f"PPO model is not loaded: {self.load_error or 'call load() first'}")

            norm_obs = self.normalize_observation(raw_obs)

            with th.no_grad():
                action_arr, _states = self.model.predict(norm_obs, deterministic=deterministic)
                action_id = int(action_arr.item() if hasattr(action_arr, "item") else action_arr)

                action_probs: Optional[Dict[str, float]] = None
                chosen_prob: Optional[float] = None
                try:
                    obs_tensor, _ = self.model.policy.obs_to_tensor(norm_obs)
                    dist = self.model.policy.get_distribution(obs_tensor)
                    if hasattr(dist, "distribution") and hasattr(dist.distribution, "probs"):
                        probs = dist.distribution.probs.detach().cpu().numpy().reshape(-1)
                        if len(probs) == len(ACTION_MAP) and np.isfinite(probs).all():
                            action_probs = {
                                ACTION_MAP[i]: round(float(probs[i]), 6) for i in range(len(ACTION_MAP))
                            }
                            chosen_prob = action_probs.get(ACTION_MAP.get(action_id, "HOLD"))
                except Exception as exc:
                    logger.debug("Could not extract policy distribution probs: %s", exc)

            signal = ACTION_MAP.get(action_id, "HOLD")
            return InferenceResult(
                action_id=action_id,
                signal=signal,
                action_probabilities=action_probs,
                chosen_probability=chosen_prob,
                deterministic=deterministic,
                model_version=self.model_version,
                vec_normalize_applied=self.vec_normalize is not None,
            )

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "loaded": self.loaded,
                "model_version": self.model_version,
                "model_path": self.model_path,
                "vec_norm_loaded": self.vec_normalize is not None,
                "vec_norm_count": float(self.vec_normalize.obs_rms.count) if self.vec_normalize else None,
                "observation_dim": TOTAL_OBSERVATION_DIM,
                "actions": list(ACTION_MAP.values()),
                "load_error": self.load_error,
            }
