"""Paper trading simulation and performance analytics module (no real trading)."""

from datetime import datetime, timezone
import json
import logging
import os
import threading
from typing import Any, Dict, List, Optional
import numpy as np

from backend.config import AppConfig
from backend.utils import ensure_utc_datetime

logger = logging.getLogger(__name__)


class PaperTradingEngine:
    """Simulates virtual XAUUSD positions from live PPO signals with risk rules.

    Completely separate from PPOInferenceEngine and strictly limited to paper
    simulation (no broker connections or real-money order execution).
    """

    def __init__(self, config: AppConfig, persistence_path: Optional[str] = None) -> None:
        self.config = config
        self.persistence_path = persistence_path if persistence_path is not None else config.paper_trades_path
        self._lock = threading.RLock()
        self._init_state()
        self._load_state()

    def _init_state(self) -> None:
        self.initial_balance: float = self.config.initial_balance
        self.balance: float = self.config.initial_balance
        self.position: int = 0  # -1 short, 0 flat, 1 long
        self.entry_price: float = 0.0
        self.entry_time_utc: Optional[str] = None
        self.position_size: float = 0.0
        self.stop_loss: float = 0.0
        self.take_profit: float = 0.0
        self.entry_cost: float = 0.0

        self.trades_today: int = 0
        self.last_trade_day: Optional[str] = None
        self.total_trades: int = 0
        self.winning_trades: int = 0
        self.realized_pnl: float = 0.0
        self.max_balance: float = self.config.initial_balance
        self.max_drawdown: float = 0.0
        self.last_mark_price: Optional[float] = None
        self.trade_history: List[Dict[str, Any]] = []
        self.equity_curve: List[Dict[str, Any]] = []

    def reset(self) -> Dict[str, Any]:
        with self._lock:
            self._init_state()
            self._save_state()
            return self.get_summary()

    def on_market_price(
        self,
        price: float,
        timestamp_utc: datetime,
        high: Optional[float] = None,
        low: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """Check stop-loss and take-profit against live market prices."""
        ts = ensure_utc_datetime(timestamp_utc)
        with self._lock:
            self.last_mark_price = float(price)
            if self.position == 0:
                return None

            check_high = float(high) if high is not None else float(price)
            check_low = float(low) if low is not None else float(price)

            if self.position == 1:
                if self.stop_loss > 0 and check_low <= self.stop_loss:
                    return self._close_position_locked(self.stop_loss, ts, reason="stop_loss")
                if self.take_profit > 0 and check_high >= self.take_profit:
                    return self._close_position_locked(self.take_profit, ts, reason="take_profit")
            elif self.position == -1:
                if self.stop_loss > 0 and check_high >= self.stop_loss:
                    return self._close_position_locked(self.stop_loss, ts, reason="stop_loss")
                if self.take_profit > 0 and check_low <= self.take_profit:
                    return self._close_position_locked(self.take_profit, ts, reason="take_profit")
        return None

    def on_signal(
        self,
        signal: str,
        price: float,
        atr: float,
        timestamp_utc: datetime,
    ) -> Optional[Dict[str, Any]]:
        """Execute virtual position transitions from a PPO signal."""
        ts = ensure_utc_datetime(timestamp_utc)
        with self._lock:
            self.last_mark_price = float(price)
            day_str = ts.date().isoformat()
            if self.last_trade_day != day_str:
                self.trades_today = 0
                self.last_trade_day = day_str

            # First evaluate SL/TP at current mark
            sl_tp_event = self.on_market_price(price, ts)
            if sl_tp_event is not None:
                # Proceed after recording SL/TP close
                pass

            risk_halted = self._is_risk_halted_locked(price)
            event: Optional[Dict[str, Any]] = None

            if signal == "BUY":
                if self.position == -1:
                    event = self._close_position_locked(price, ts, reason="reverse_to_buy")
                if self.position == 0 and not risk_halted and self.trades_today < self.config.max_trades_per_day:
                    event = self._open_position_locked(1, price, atr, ts)
            elif signal == "SELL":
                if self.position == 1:
                    event = self._close_position_locked(price, ts, reason="reverse_to_sell")
                if self.position == 0 and not risk_halted and self.trades_today < self.config.max_trades_per_day:
                    event = self._open_position_locked(-1, price, atr, ts)

            self._update_drawdown_locked(price)
            self._save_state()
            return event or sl_tp_event

    def get_position_state(self, current_price: float) -> np.ndarray:
        """Return the 7-dim position state matching XAUUSDTradingEnv._get_observation()."""
        with self._lock:
            price = float(current_price) if current_price > 0 else 1.0
            bal = max(self.balance, 1e-6)
            unrealized = self._unrealized_pnl_locked(price)
            return np.array(
                [
                    self.balance / self.initial_balance,
                    float(self.position),
                    self.entry_price / price if self.entry_price > 0 else 0.0,
                    unrealized / bal,
                    self.position_size / bal,
                    self.stop_loss / price if self.stop_loss > 0 else 0.0,
                    self.trades_today / max(1, self.config.max_trades_per_day),
                ],
                dtype=np.float32,
            )

    def get_summary(self, current_price: Optional[float] = None) -> Dict[str, Any]:
        with self._lock:
            mark = float(current_price) if current_price is not None else (self.last_mark_price or 0.0)
            unrealized = self._unrealized_pnl_locked(mark) if mark > 0 else 0.0
            equity = self.balance + unrealized
            total_pnl = equity - self.initial_balance
            return_pct = (total_pnl / self.initial_balance) * 100.0 if self.initial_balance > 0 else 0.0

            wins_pnl = sum(t["net_pnl"] for t in self.trade_history if t["net_pnl"] > 0)
            loss_pnl = abs(sum(t["net_pnl"] for t in self.trade_history if t["net_pnl"] < 0))
            if loss_pnl > 0:
                profit_factor: Optional[float] = round(wins_pnl / loss_pnl, 3)
            elif wins_pnl > 0:
                profit_factor = None  # Infinite (no losing trades yet)
            else:
                profit_factor = 0.0

            win_rate = (self.winning_trades / self.total_trades * 100.0) if self.total_trades > 0 else 0.0
            open_pos = None
            if self.position != 0:
                open_pos = {
                    "side": "LONG" if self.position == 1 else "SHORT",
                    "entry_price": round(self.entry_price, 4),
                    "entry_time_utc": self.entry_time_utc,
                    "position_size": round(self.position_size, 4),
                    "stop_loss": round(self.stop_loss, 4),
                    "take_profit": round(self.take_profit, 4),
                    "unrealized_pnl": round(unrealized, 2),
                }

            return {
                "paper_trading_only": True,
                "initial_balance": round(self.initial_balance, 2),
                "balance": round(self.balance, 2),
                "equity": round(equity, 2),
                "realized_pnl": round(self.realized_pnl, 2),
                "unrealized_pnl": round(unrealized, 2),
                "total_pnl": round(total_pnl, 2),
                "return_pct": round(return_pct, 2),
                "total_trades": self.total_trades,
                "winning_trades": self.winning_trades,
                "losing_trades": self.total_trades - self.winning_trades,
                "win_rate_pct": round(win_rate, 2),
                "max_drawdown_pct": round(self.max_drawdown * 100.0, 2),
                "profit_factor": profit_factor,
                "trades_today": self.trades_today,
                "max_trades_per_day": self.config.max_trades_per_day,
                "max_drawdown_limit_pct": round(self.config.max_drawdown_limit * 100.0, 2),
                "risk_halted": self._is_risk_halted_locked(mark if mark > 0 else None),
                "open_position": open_pos,
                "trades": list(reversed(self.trade_history[-100:])),
                "equity_curve": self.equity_curve[-200:],
            }

    def _open_position_locked(
        self,
        direction: int,
        price: float,
        atr: float,
        ts: datetime,
    ) -> Optional[Dict[str, Any]]:
        safe_atr = max(float(atr), price * 0.0005, 0.1)
        stop_distance = safe_atr * self.config.atr_sl_multiplier
        tp_distance = safe_atr * self.config.atr_tp_multiplier

        stop_loss = price - stop_distance if direction == 1 else price + stop_distance
        take_profit = price + tp_distance if direction == 1 else price - tp_distance

        risk_amount = self.balance * self.config.max_risk_per_trade
        position_size = risk_amount / stop_distance
        entry_cost = price * position_size * (self.config.transaction_cost + self.config.slippage)

        if entry_cost > self.balance * 0.1 or self.balance <= 0:
            return None

        self.position = direction
        self.entry_price = float(price)
        self.entry_time_utc = ts.isoformat()
        self.position_size = float(position_size)
        self.stop_loss = float(stop_loss)
        self.take_profit = float(take_profit)
        self.entry_cost = float(entry_cost)
        self.balance -= entry_cost
        self.realized_pnl -= entry_cost
        self.trades_today += 1

        return {
            "event": "OPEN",
            "side": "LONG" if direction == 1 else "SHORT",
            "price": round(price, 4),
            "size": round(position_size, 4),
            "stop_loss": round(stop_loss, 4),
            "take_profit": round(take_profit, 4),
            "cost": round(entry_cost, 4),
            "timestamp_utc": ts.isoformat(),
        }

    def _close_position_locked(
        self,
        exit_price: float,
        ts: datetime,
        reason: str,
    ) -> Dict[str, Any]:
        if self.position == 1:
            gross_pnl = (exit_price - self.entry_price) * self.position_size
        else:
            gross_pnl = (self.entry_price - exit_price) * self.position_size

        exit_cost = exit_price * self.position_size * (self.config.transaction_cost + self.config.slippage)
        net_after_exit = gross_pnl - exit_cost
        total_trade_net_pnl = net_after_exit - self.entry_cost

        self.balance += net_after_exit
        self.realized_pnl += net_after_exit
        self.total_trades += 1
        if total_trade_net_pnl > 0:
            self.winning_trades += 1

        trade_record = {
            "id": self.total_trades,
            "side": "LONG" if self.position == 1 else "SHORT",
            "entry_time_utc": self.entry_time_utc,
            "exit_time_utc": ts.isoformat(),
            "entry_price": round(self.entry_price, 4),
            "exit_price": round(exit_price, 4),
            "position_size": round(self.position_size, 4),
            "gross_pnl": round(gross_pnl, 2),
            "total_cost": round(self.entry_cost + exit_cost, 2),
            "net_pnl": round(total_trade_net_pnl, 2),
            "reason": reason,
            "balance_after": round(self.balance, 2),
        }
        self.trade_history.append(trade_record)
        self.equity_curve.append({"timestamp_utc": ts.isoformat(), "equity": round(self.balance, 2)})

        self.position = 0
        self.entry_price = 0.0
        self.entry_time_utc = None
        self.position_size = 0.0
        self.stop_loss = 0.0
        self.take_profit = 0.0
        self.entry_cost = 0.0

        self._update_drawdown_locked(exit_price)
        return {"event": "CLOSE", **trade_record}

    def _unrealized_pnl_locked(self, price: float) -> float:
        if self.position == 0 or price <= 0:
            return 0.0
        if self.position == 1:
            return (price - self.entry_price) * self.position_size
        return (self.entry_price - price) * self.position_size

    def _update_drawdown_locked(self, price: Optional[float]) -> None:
        equity = self.balance + (self._unrealized_pnl_locked(price) if price and price > 0 else 0.0)
        self.max_balance = max(self.max_balance, equity)
        if self.max_balance > 0:
            dd = max(0.0, (self.max_balance - equity) / self.max_balance)
            self.max_drawdown = max(self.max_drawdown, dd)

    def _is_risk_halted_locked(self, price: Optional[float]) -> bool:
        self._update_drawdown_locked(price)
        return self.max_drawdown >= self.config.max_drawdown_limit

    def _save_state(self) -> None:
        if not self.persistence_path:
            return
        try:
            os.makedirs(os.path.dirname(self.persistence_path), exist_ok=True)
            state = {
                "initial_balance": self.initial_balance,
                "balance": self.balance,
                "position": self.position,
                "entry_price": self.entry_price,
                "entry_time_utc": self.entry_time_utc,
                "position_size": self.position_size,
                "stop_loss": self.stop_loss,
                "take_profit": self.take_profit,
                "entry_cost": self.entry_cost,
                "trades_today": self.trades_today,
                "last_trade_day": self.last_trade_day,
                "total_trades": self.total_trades,
                "winning_trades": self.winning_trades,
                "realized_pnl": self.realized_pnl,
                "max_balance": self.max_balance,
                "max_drawdown": self.max_drawdown,
                "trade_history": self.trade_history[-500:],
                "equity_curve": self.equity_curve[-500:],
            }
            tmp_path = f"{self.persistence_path}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2)
            os.replace(tmp_path, self.persistence_path)
        except Exception as exc:
            logger.warning("Failed to persist paper trading state: %s", exc)

    def _load_state(self) -> None:
        if not self.persistence_path or not os.path.exists(self.persistence_path):
            return
        try:
            with open(self.persistence_path, "r", encoding="utf-8") as f:
                state = json.load(f)
            self.initial_balance = float(state.get("initial_balance", self.initial_balance))
            self.balance = float(state.get("balance", self.balance))
            self.position = int(state.get("position", 0))
            self.entry_price = float(state.get("entry_price", 0.0))
            self.entry_time_utc = state.get("entry_time_utc")
            self.position_size = float(state.get("position_size", 0.0))
            self.stop_loss = float(state.get("stop_loss", 0.0))
            self.take_profit = float(state.get("take_profit", 0.0))
            self.entry_cost = float(state.get("entry_cost", 0.0))
            self.trades_today = int(state.get("trades_today", 0))
            self.last_trade_day = state.get("last_trade_day")
            self.total_trades = int(state.get("total_trades", 0))
            self.winning_trades = int(state.get("winning_trades", 0))
            self.realized_pnl = float(state.get("realized_pnl", 0.0))
            self.max_balance = float(state.get("max_balance", self.initial_balance))
            self.max_drawdown = float(state.get("max_drawdown", 0.0))
            self.trade_history = list(state.get("trade_history", []))
            self.equity_curve = list(state.get("equity_curve", []))
        except Exception as exc:
            logger.warning("Failed to load paper trading state, starting fresh: %s", exc)
