"""
XAUUSD Trading Environment for PPO Agent
Module 2: Gym-style Environment with Risk Management

This environment uses preprocessed data from Module 1 and provides:
- Multi-timeframe state representation
- Risk-managed trading with stop-loss and position sizing
- Realistic transaction costs and slippage
- Reward shaping for stable PPO training
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any, Optional
from enum import IntEnum

# ============================================================================
# ACTION DEFINITIONS
# ============================================================================

class Actions(IntEnum):
    """Trading actions"""
    HOLD = 0
    BUY = 1
    SELL = 2


# ============================================================================
# TRADING ENVIRONMENT
# ============================================================================

class XAUUSDTradingEnv(gym.Env):
    """
    Custom Trading Environment for XAUUSD that follows gym interface.
    
    Features:
    - Multi-timeframe state space (1m execution, 5m/15m/1h context)
    - Risk management (max 1% per trade, ATR-based stop-loss)
    - Realistic costs (spread, commission, slippage)
    - Position management (long/short/flat)
    - Reward shaping for PPO stability
    """
    
    metadata = {'render_modes': ['human']}
    
    def __init__(
        self,
        df: pd.DataFrame,
        initial_balance: float = 10000.0,
        max_risk_per_trade: float = 0.01,  # 1% risk per trade
        transaction_cost: float = 0.0001,   # 1 pip = 0.01% for gold
        slippage: float = 0.00005,          # 0.5 pips average slippage
        atr_multiplier: float = 2.0,        # Stop-loss = 2 × ATR
        max_trades_per_day: int = 10,
        lookback_window: int = 50,
        normalize_state: bool = True,
        reward_scaling: float = 1.0
    ):
        """
        Initialize the trading environment.
        
        Args:
            df: Preprocessed DataFrame from Module 1
            initial_balance: Starting account balance
            max_risk_per_trade: Maximum risk per trade as fraction of balance
            transaction_cost: Cost per trade (spread + commission)
            slippage: Average slippage per trade
            atr_multiplier: Multiplier for ATR-based stop-loss
            max_trades_per_day: Maximum number of trades allowed per day
            lookback_window: Number of past observations in state
            normalize_state: Whether to normalize state features
            reward_scaling: Scale factor for rewards
        """
        super().__init__()
        
        # Store configuration
        self.df = df.copy()
        self.initial_balance = initial_balance
        self.max_risk_per_trade = max_risk_per_trade
        self.transaction_cost = transaction_cost
        self.slippage = slippage
        self.atr_multiplier = atr_multiplier
        self.max_trades_per_day = max_trades_per_day
        self.lookback_window = lookback_window
        self.normalize_state = normalize_state
        self.reward_scaling = reward_scaling
        
        # Validate DataFrame
        self._validate_dataframe()
        
        # Define feature groups for state construction
        self._define_feature_groups()
        
        # Action space: 0=HOLD, 1=BUY, 2=SELL
        self.action_space = spaces.Discrete(3)
        
        # Observation space
        self.observation_space = self._create_observation_space()
        
        # Initialize episode variables
        self.current_step = None
        self.balance = None
        self.position = None
        self.entry_price = None
        self.stop_loss = None
        self.position_size = None
        self.trades_today = None
        self.last_trade_day = None
        self.total_trades = None
        self.winning_trades = None
        self.trade_history = None
        
        # Statistics
        self.max_balance = None
        self.max_drawdown = None
        
    def _validate_dataframe(self):
        """Validate that DataFrame has required columns"""
        required_cols = [
            'Open', 'High', 'Low', 'Close', 'Volume',
            'ATR', 'RSI_14', 'MACD', 'EMA_20', 'returns'
        ]
        
        missing = [col for col in required_cols if col not in self.df.columns]
        if missing:
            raise ValueError(f"DataFrame missing required columns: {missing}")
        
        # Remove any remaining NaN values
        self.df = self.df.dropna()
        
        if len(self.df) < self.lookback_window + 100:
            raise ValueError(f"DataFrame too short. Need at least {self.lookback_window + 100} rows")
        
        print(f"✓ Environment initialized with {len(self.df)} data points")
    
    def _define_feature_groups(self):
        """Define feature groups for state construction"""
        
        # Core OHLCV features
        self.price_features = ['Open', 'High', 'Low', 'Close', 'Volume']
        
        # Technical indicators
        self.technical_features = []
        for col in self.df.columns:
            if any(indicator in col for indicator in 
                   ['RSI', 'EMA', 'MACD', 'ATR', 'BB_', 'volatility']):
                self.technical_features.append(col)
        
        # Multi-timeframe features
        self.mtf_features = []
        for col in self.df.columns:
            if any(tf in col for tf in ['_1m', '_15m', '_1h']):
                self.mtf_features.append(col)
        
        # Price action features
        self.price_action_features = []
        for col in self.df.columns:
            if any(pa in col for pa in ['returns', 'ratio', 'momentum']):
                self.price_action_features.append(col)
        
        # Time features
        self.time_features = []
        for col in self.df.columns:
            if any(t in col for t in ['hour', 'day', 'session']):
                self.time_features.append(col)
        
        # All market features (exclude position-related features)
        self.market_features = (
            self.price_features + 
            self.technical_features + 
            self.mtf_features + 
            self.price_action_features + 
            self.time_features
        )
        
        # Remove duplicates and ensure all exist
        self.market_features = [f for f in self.market_features if f in self.df.columns]
        self.market_features = list(dict.fromkeys(self.market_features))  # Remove duplicates
        
        print(f"✓ Using {len(self.market_features)} market features for state")
    
    def _create_observation_space(self):
        """Create observation space"""
        
        # Market features (normalized)
        n_market = len(self.market_features)
        
        # Position features (7): balance, position, entry_price, unrealized_pnl,
        #                        position_size, stop_loss, trades_today
        n_position = 7
        
        # Total features
        n_features = n_market + n_position
        
        # For simplicity, use Box with reasonable bounds
        # In practice, normalized features should be roughly [-3, 3]
        obs_low = np.full(n_features, -10.0, dtype=np.float32)
        obs_high = np.full(n_features, 10.0, dtype=np.float32)
        
        return spaces.Box(low=obs_low, high=obs_high, dtype=np.float32)
    
    def reset(
        self, 
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment to initial state"""
        super().reset(seed=seed)
        
        # Reset to a random starting point (but leave room for lookback)
        if options and 'start_step' in options:
            self.current_step = options['start_step']
        else:
            self.current_step = np.random.randint(
                self.lookback_window, 
                len(self.df) - 1000  # Leave room for episode
            )
        
        # Reset account state
        self.balance = self.initial_balance
        self.position = 0  # -1: short, 0: flat, 1: long
        self.entry_price = 0.0
        self.stop_loss = 0.0
        self.position_size = 0.0
        self.trades_today = 0
        self.last_trade_day = None
        self.total_trades = 0
        self.winning_trades = 0
        self.trade_history = []
        
        # Statistics
        self.max_balance = self.initial_balance
        self.max_drawdown = 0.0
        
        # Get initial observation
        obs = self._get_observation()
        info = self._get_info()
        
        return obs, info
    
    def _get_observation(self) -> np.ndarray:
        """Construct observation from current state"""
        
        # Get current market data
        current_data = self.df.iloc[self.current_step]
        
        # Extract market features
        market_state = []
        for feature in self.market_features:
            value = current_data[feature]
            market_state.append(float(value))
        
        market_state = np.array(market_state, dtype=np.float32)
        
        # Normalize market features if requested
        if self.normalize_state:
            # Use robust scaling (subtract median, divide by IQR)
            # Pre-compute statistics for efficiency in production
            market_state = self._normalize_features(market_state)
        
        # Position features (not normalized, already in reasonable scale)
        position_state = np.array([
            self.balance / self.initial_balance,  # Relative balance
            float(self.position),                 # Position: -1, 0, 1
            self.entry_price / current_data['Close'] if self.entry_price > 0 else 0.0,
            self._calculate_unrealized_pnl() / self.balance,  # Relative unrealized P&L
            self.position_size / self.balance,    # Relative position size
            self.stop_loss / current_data['Close'] if self.stop_loss > 0 else 0.0,
            self.trades_today / self.max_trades_per_day  # Trade count ratio
        ], dtype=np.float32)
        
        # Concatenate all features
        observation = np.concatenate([market_state, position_state])
        
        # Clip to prevent extreme values
        observation = np.clip(observation, -10.0, 10.0)
        
        return observation
    
    def _normalize_features(self, features: np.ndarray) -> np.ndarray:
        """Simple min-max normalization (can be replaced with more robust methods)"""
        # For production, pre-compute and store normalization parameters
        # Here we use simple clipping for demonstration
        return np.clip(features, -5.0, 5.0)
    
    def _calculate_unrealized_pnl(self) -> float:
        """Calculate unrealized profit/loss for open position"""
        if self.position == 0:
            return 0.0
        
        current_price = self.df.iloc[self.current_step]['Close']
        
        if self.position == 1:  # Long
            pnl = (current_price - self.entry_price) * self.position_size
        else:  # Short
            pnl = (self.entry_price - current_price) * self.position_size
        
        return pnl
    
    def _get_info(self) -> Dict[str, Any]:
        """Get additional information about current state"""
        current_data = self.df.iloc[self.current_step]
        
        return {
            'step': self.current_step,
            'balance': self.balance,
            'position': self.position,
            'unrealized_pnl': self._calculate_unrealized_pnl(),
            'total_trades': self.total_trades,
            'win_rate': self.winning_trades / max(1, self.total_trades),
            'max_drawdown': self.max_drawdown,
            'current_price': current_data['Close'],
            'timestamp': self.df.index[self.current_step]
        }
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute one step in the environment.
        
        Args:
            action: 0=HOLD, 1=BUY, 2=SELL
            
        Returns:
            observation, reward, terminated, truncated, info
        """
        
        # Check if episode should terminate
        terminated = False
        truncated = False
        
        # Get current market data
        current_data = self.df.iloc[self.current_step]
        current_price = current_data['Close']
        current_atr = current_data['ATR']
        
        # Reset trades counter if new day
        current_day = self.df.index[self.current_step].date()
        if self.last_trade_day != current_day:
            self.trades_today = 0
            self.last_trade_day = current_day
        
        # Initialize reward
        reward = 0.0
        
        # Check stop-loss before processing action
        if self.position != 0:
            stop_loss_hit = self._check_stop_loss(current_price)
            if stop_loss_hit:
                reward += self._close_position(current_price, reason='stop_loss')
        
        # Process action
        if action == Actions.BUY:
            reward += self._execute_buy(current_price, current_atr)
        elif action == Actions.SELL:
            reward += self._execute_sell(current_price, current_atr)
        else:  # HOLD
            # Small penalty for holding (encourage action)
            reward -= 0.0001
            
            # Reward for profitable open position
            if self.position != 0:
                unrealized_pnl = self._calculate_unrealized_pnl()
                reward += unrealized_pnl / self.balance * 0.01  # Small reward for unrealized gains
        
        # Move to next step
        self.current_step += 1
        
        # Check termination conditions
        if self.current_step >= len(self.df) - 1:
            truncated = True
            # Close any open position at end
            if self.position != 0:
                reward += self._close_position(current_price, reason='episode_end')
        
        # Check if balance is depleted
        if self.balance <= self.initial_balance * 0.5:  # 50% drawdown
            terminated = True
            reward -= 10.0  # Large penalty for losing too much
        
        # Update statistics
        self.max_balance = max(self.max_balance, self.balance)
        current_drawdown = (self.max_balance - self.balance) / self.max_balance
        self.max_drawdown = max(self.max_drawdown, current_drawdown)
        
        # Scale reward
        reward *= self.reward_scaling
        
        # Get next observation
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, reward, terminated, truncated, info
    
    def _execute_buy(self, price: float, atr: float) -> float:
        """Execute buy action"""
        
        # Check if we can trade
        if self.trades_today >= self.max_trades_per_day:
            return -0.1  # Penalty for over-trading
        
        # If short, close short position first
        if self.position == -1:
            reward = self._close_position(price, reason='reverse')
        else:
            reward = 0.0
        
        # If already long, do nothing
        if self.position == 1:
            return reward - 0.05  # Small penalty for redundant action
        
        # Open long position
        return reward + self._open_position(1, price, atr)
    
    def _execute_sell(self, price: float, atr: float) -> float:
        """Execute sell action"""
        
        # Check if we can trade
        if self.trades_today >= self.max_trades_per_day:
            return -0.1  # Penalty for over-trading
        
        # If long, close long position first
        if self.position == 1:
            reward = self._close_position(price, reason='reverse')
        else:
            reward = 0.0
        
        # If already short, do nothing
        if self.position == -1:
            return reward - 0.05  # Small penalty for redundant action
        
        # Open short position
        return reward + self._open_position(-1, price, atr)
    
    def _open_position(self, direction: int, price: float, atr: float) -> float:
        """
        Open a new position with risk management.
        
        Args:
            direction: 1 for long, -1 for short
            price: Entry price
            atr: Current ATR for stop-loss calculation
        """
        
        # Calculate stop-loss based on ATR
        stop_distance = atr * self.atr_multiplier
        
        if direction == 1:  # Long
            stop_loss = price - stop_distance
        else:  # Short
            stop_loss = price + stop_distance
        
        # Calculate position size based on risk management
        # Risk per trade = balance * max_risk_per_trade
        # Position size = Risk / Stop distance
        risk_amount = self.balance * self.max_risk_per_trade
        position_size = risk_amount / stop_distance
        
        # Apply transaction costs
        cost = price * position_size * (self.transaction_cost + self.slippage)
        
        # Check if we have enough balance
        if cost > self.balance * 0.1:  # Don't use more than 10% for costs
            return -0.2  # Penalty for insufficient balance
        
        # Update state
        self.position = direction
        self.entry_price = price
        self.stop_loss = stop_loss
        self.position_size = position_size
        self.balance -= cost
        self.trades_today += 1
        self.total_trades += 1
        
        # Small reward for opening position (encourages exploration)
        return 0.01
    
    def _close_position(self, price: float, reason: str = 'manual') -> float:
        """Close current position and calculate P&L"""
        
        if self.position == 0:
            return 0.0
        
        # Calculate P&L
        if self.position == 1:  # Close long
            pnl = (price - self.entry_price) * self.position_size
        else:  # Close short
            pnl = (self.entry_price - price) * self.position_size
        
        # Apply transaction costs
        cost = price * self.position_size * (self.transaction_cost + self.slippage)
        net_pnl = pnl - cost
        
        # Update balance
        self.balance += net_pnl
        
        # Track winning trades
        if net_pnl > 0:
            self.winning_trades += 1
        
        # Record trade
        self.trade_history.append({
            'entry_price': self.entry_price,
            'exit_price': price,
            'position': self.position,
            'pnl': net_pnl,
            'reason': reason,
            'step': self.current_step
        })
        
        # Reset position
        self.position = 0
        self.entry_price = 0.0
        self.stop_loss = 0.0
        self.position_size = 0.0
        
        # Reward is normalized P&L
        reward = net_pnl / self.initial_balance * 100  # Scale to percentage
        
        # Extra penalty if stopped out
        if reason == 'stop_loss':
            reward *= 1.5  # Amplify loss penalty
        
        return reward
    
    def _check_stop_loss(self, current_price: float) -> bool:
        """Check if stop-loss has been hit"""
        
        if self.position == 0:
            return False
        
        if self.position == 1:  # Long position
            if current_price <= self.stop_loss:
                return True
        else:  # Short position
            if current_price >= self.stop_loss:
                return True
        
        return False
    
    def render(self, mode: str = 'human'):
        """Render the environment state"""
        
        if mode != 'human':
            return
        
        info = self._get_info()
        
        print(f"\n{'='*60}")
        print(f"Step: {info['step']} | Time: {info['timestamp']}")
        print(f"{'='*60}")
        print(f"Balance: ${info['balance']:.2f} | Position: {info['position']}")
        print(f"Price: ${info['current_price']:.2f} | Unrealized P&L: ${info['unrealized_pnl']:.2f}")
        print(f"Trades: {info['total_trades']} | Win Rate: {info['win_rate']:.2%}")
        print(f"Max Drawdown: {info['max_drawdown']:.2%}")
        print(f"{'='*60}\n")
    
    def get_episode_statistics(self) -> Dict[str, Any]:
        """Get detailed statistics for the episode"""
        
        if not self.trade_history:
            return {
                'total_return': 0.0,
                'total_trades': 0,
                'win_rate': 0.0,
                'avg_profit': 0.0,
                'avg_loss': 0.0,
                'profit_factor': 0.0,
                'max_drawdown': 0.0
            }
        
        trades_df = pd.DataFrame(self.trade_history)
        
        total_return = (self.balance - self.initial_balance) / self.initial_balance
        total_pnl = trades_df['pnl'].sum()
        winning_trades_pnl = trades_df[trades_df['pnl'] > 0]['pnl'].sum()
        losing_trades_pnl = abs(trades_df[trades_df['pnl'] < 0]['pnl'].sum())
        
        profit_factor = winning_trades_pnl / losing_trades_pnl if losing_trades_pnl > 0 else float('inf')
        
        return {
            'total_return': total_return,
            'total_pnl': total_pnl,
            'total_trades': len(trades_df),
            'winning_trades': len(trades_df[trades_df['pnl'] > 0]),
            'losing_trades': len(trades_df[trades_df['pnl'] < 0]),
            'win_rate': self.winning_trades / len(trades_df),
            'avg_profit': trades_df[trades_df['pnl'] > 0]['pnl'].mean() if len(trades_df[trades_df['pnl'] > 0]) > 0 else 0.0,
            'avg_loss': trades_df[trades_df['pnl'] < 0]['pnl'].mean() if len(trades_df[trades_df['pnl'] < 0]) > 0 else 0.0,
            'profit_factor': profit_factor,
            'max_drawdown': self.max_drawdown,
            'final_balance': self.balance
        }


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def create_train_test_envs(
    df: pd.DataFrame,
    train_ratio: float = 0.8,
    **env_kwargs
) -> Tuple[XAUUSDTradingEnv, XAUUSDTradingEnv]:
    """
    Create training and testing environments with temporal split.
    
    Args:
        df: Full preprocessed DataFrame
        train_ratio: Ratio of data to use for training
        **env_kwargs: Additional arguments for environment
        
    Returns:
        train_env, test_env
    """
    
    split_idx = int(len(df) * train_ratio)
    
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    
    print(f"Train set: {len(train_df)} samples ({df.index[0]} to {train_df.index[-1]})")
    print(f"Test set:  {len(test_df)} samples ({test_df.index[0]} to {df.index[-1]})")
    
    train_env = XAUUSDTradingEnv(train_df, **env_kwargs)
    test_env = XAUUSDTradingEnv(test_df, **env_kwargs)
    
    return train_env, test_env


def test_environment(env: XAUUSDTradingEnv, n_episodes: int = 5):
    """
    Test the environment with random actions.
    
    Args:
        env: Trading environment
        n_episodes: Number of episodes to test
    """
    
    print(f"\n{'='*60}")
    print(f"TESTING ENVIRONMENT WITH RANDOM ACTIONS")
    print(f"{'='*60}\n")
    
    episode_stats = []
    
    for episode in range(n_episodes):
        obs, info = env.reset()
        done = False
        total_reward = 0
        steps = 0
        
        print(f"\nEpisode {episode + 1}/{n_episodes}")
        print("-" * 40)
        
        while not done:
            action = env.action_space.sample()  # Random action
            obs, reward, terminated, truncated, info = env.step(action)
            
            total_reward += reward
            steps += 1
            done = terminated or truncated
            
            # Render every 100 steps
            if steps % 100 == 0:
                env.render()
        
        # Get episode statistics
        stats = env.get_episode_statistics()
        stats['episode'] = episode + 1
        stats['total_reward'] = total_reward
        stats['steps'] = steps
        episode_stats.append(stats)
        
        print(f"\nEpisode {episode + 1} Summary:")
        print(f"  Steps: {steps}")
        print(f"  Total Reward: {total_reward:.2f}")
        print(f"  Total Return: {stats['total_return']:.2%}")
        print(f"  Win Rate: {stats['win_rate']:.2%}")
        print(f"  Profit Factor: {stats['profit_factor']:.2f}")
        print(f"  Max Drawdown: {stats['max_drawdown']:.2%}")
    
    # Overall statistics
    stats_df = pd.DataFrame(episode_stats)
    
    print(f"\n{'='*60}")
    print(f"OVERALL STATISTICS ({n_episodes} episodes)")
    print(f"{'='*60}")
    print(f"\nAverage Return: {stats_df['total_return'].mean():.2%}")
    print(f"Average Win Rate: {stats_df['win_rate'].mean():.2%}")
    print(f"Average Profit Factor: {stats_df['profit_factor'].mean():.2f}")
    print(f"Average Max Drawdown: {stats_df['max_drawdown'].mean():.2%}")
    print(f"Average Trades per Episode: {stats_df['total_trades'].mean():.1f}")
    
    return stats_df


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    
    print("\n" + "="*60)
    print("XAUUSD TRADING ENVIRONMENT - MODULE 2")
    print("="*60 + "\n")
    
    # Load preprocessed data from Module 1
    print("Loading preprocessed data...")
    df = pd.read_csv(r'C:\Users\Administrator\OneDrive\Documents\Tradingbot\data\xauusd_prepared_data.csv', index_col=0, parse_dates=True)
    print(f"✓ Loaded {len(df)} data points")
    print(f"  Columns: {len(df.columns)}")
    print(f"  Date range: {df.index[0]} to {df.index[-1]}")
    
    # Create train/test environments
    print("\nCreating train/test environments...")
    train_env, test_env = create_train_test_envs(
        df,
        train_ratio=0.8,
        initial_balance=10000.0,
        max_risk_per_trade=0.01,
        transaction_cost=0.0001,
        slippage=0.00005,
        atr_multiplier=2.0,
        max_trades_per_day=10,
        normalize_state=True,
        reward_scaling=1.0
    )
    
    print("\n✓ Environments created successfully!")
    print(f"  Observation space: {train_env.observation_space.shape}")
    print(f"  Action space: {train_env.action_space.n} actions")
    
    # Test the environment
    print("\nTesting environment with random actions...")
    test_stats = test_environment(train_env, n_episodes=3)
    
    print("\n" + "="*60)
    print("ENVIRONMENT READY FOR PPO TRAINING (Module 3)")
    print("="*60)
    print("\nNext steps:")
    print("1. Use train_env for PPO training")
    print("2. Use test_env for evaluation")
    print("3. Monitor episode statistics for training progress")
    print("="*60 + "\n")