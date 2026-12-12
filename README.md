# Risk-Aware PPO XAUUSD Trading Platform (Historical Research + Live Prediction)

**Title:** *"A Risk-Aware Proximal Policy Optimization Framework for Intelligent XAUUSD Gold Trading Signal Prediction and Analysis."*

This platform upgrades the original historical XAUUSD PPO research system into a hybrid AI trading intelligence dashboard supporting:

- Historical XAUUSD dataset analysis & preserved PPO training environment (`env/gold_trading_env.py`, `Module_3_PPO_Training.ipynb`)
- Real-time XAUUSD live market data ingestion (WebSocket streaming + REST warmup/fallback)
- Causal live technical indicator & multi-timeframe feature engineering matching the PPO training observation space (`48` dimensions: `41` market features + `7` position features)
- Genuine inference using the pre-trained PPO model (`models/ppo_xauusd_final.zip`) and frozen `VecNormalize` statistics (`models/vec_normalize.pkl`)
- Real-time Server-Sent Events (SSE) updates to the React + TradingView Lightweight Charts dashboard
- Isolated **Paper Trading** simulation & performance analytics (no real-money execution)

---

## Architecture Overview

```text
LIVE MARKET PROVIDER (Twelve Data / Finnhub / OANDA / Swissquote BBO)
        │  (WebSocket / HTTP Stream + REST Historical Warmup & Fallback)
        ▼
backend/market_data/service.py & candle_buffer.py
        │  (UTC normalization, validation, deduplication, tick → candle aggregation)
        ▼
backend/features/feature_pipeline.py
        │  (Exact 41 causal market features + 7 position state features = 48-dim obs)
        ▼
backend/inference.py (PPOInferenceEngine)
        │  (Frozen VecNormalize -> PPO.predict(deterministic=True) + policy distribution probs)
        ▼
backend/live_engine.py (LivePredictionEngine)
        ├──► backend/paper_trading.py (Virtual P&L, ATR SL/TP, Drawdown Guard)
        └──► SSEEventBus (/api/live/stream) + REST Endpoints ──► React Dashboard (frontend/)
```

---

## Live Market Data Providers

Configure `MARKET_DATA_PROVIDER` in `.env` (or choose directly in the dashboard):

| Provider | Transport | Historical Warmup | Credentials Needed | Feed Type |
| :--- | :--- | :--- | :--- | :--- |
| `twelvedata` | WebSocket (`wss://ws.twelvedata.com/v1/quotes/price`) + REST fallback | Yes (`/time_series`, instant 210+ bar warmup) | `TWELVEDATA_API_KEY` | Live WebSocket |
| `finnhub` | WebSocket (`wss://ws.finnhub.io`) + REST fallback | Yes (`/api/v1/forex/candle`) | `FINNHUB_API_KEY` | Live WebSocket |
| `oanda` | HTTP Stream (`stream-fxpractice.oanda.com`) + REST fallback | Yes (`/v3/accounts/.../candles`) | `OANDA_API_KEY`, `OANDA_ACCOUNT_ID`, `OANDA_ENV` | Live Stream |
| `swissquote` | REST Polling (`bboquotes/instrument/XAU/USD`) | No (builds candles from live quotes; requires waiting for warmup) | None | Live REST BBO |
| `auto` (default) | Selects `twelvedata` → `oanda` → `finnhub` → `swissquote` based on configured keys | Depends on selected provider | Optional | Auto |

> **Note:** For instant live PPO predictions on startup, configuring `TWELVEDATA_API_KEY`, `OANDA_API_KEY`, or `FINNHUB_API_KEY` is recommended because those providers supply the 210+ historical candles required to compute `EMA_200` and rolling volatility immediately. With `swissquote` (zero-key), live prices and candlesticks stream immediately while `EMA_200` warms up over time.

---

## Setup & Installation

### 1. Environment Variables
Copy `.env.example` to `.env` and add your preferred provider key:

```bash
cp .env.example .env
```

### 2. Python Backend Setup
```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Frontend Setup
```bash
cd frontend
npm install
cd ..
```

---

## Running the Application

### Start Backend (Port 5000)
```bash
.venv/bin/python backend/app.py
```

### Start Frontend (Port 5173)
```bash
cd frontend
npm run dev
```

Open `http://localhost:5173` in your browser.

---

## PPO Model Loading & Observation Parity

- **Model File:** `models/ppo_xauusd_final.zip` (Stable-Baselines3 PPO, `Discrete(3)`: `0=HOLD`, `1=BUY`, `2=SELL`)
- **Normalizer:** `models/vec_normalize.pkl` (48-dim `RunningMeanStd`; forced into `training=False`, `norm_reward=False` at inference time)
- **Feature Ordering:** `backend/features/feature_pipeline.py` enforces the exact 41-feature ordering of `XAUUSDTradingEnv.market_features`, applies `[-5, 5]` market clipping and `[-10, 10]` observation clipping, and extracts real policy action probabilities directly from `model.policy.get_distribution(...)`.
- **Existing Model Preservation:** The inference engine loads the pre-trained model read-only and never retrains or overwrites `models/`.

---

## Activating Live Predictions

1. Ensure the backend (`http://127.0.0.1:5000`) and frontend (`http://localhost:5173`) are running.
2. In the **LIVE MARKET / LIVE PREDICTION** section:
   - Choose a **Timeframe** (`1m`, `5m`, `15m`, or `1h`).
   - Choose a **Market Data Provider** (`Auto` or specific provider).
   - Choose **Prediction Trigger** (`Completed Candle` by default to prevent mid-bar noise, or `Intrabar`).
3. Click **Start Live Prediction**.
4. Once `closed_candles >= 210` (`EMA_200` warmup), the PPO model automatically generates predictions on each completed candle (deduplicated per candle timestamp) and updates the chart, indicator grid, prediction history, and paper trading simulation via SSE.

---

## API Endpoints

### Preserved Legacy Endpoints
- `GET /` — API & model health status
- `POST /predict` — Historical CSV evaluation endpoint

### New Live Endpoints
- `GET /api/live/status` — Engine, market feed, warmup, model, and paper trading status
- `GET /api/live/providers` — Supported providers and credential readiness
- `GET /api/live/price` — Latest validated XAUUSD tick & price delta
- `GET /api/live/candles` — Rolling UTC OHLCV candle buffer
- `GET /api/live/prediction` — Latest live PPO prediction & real policy probabilities
- `GET /api/live/prediction/history` — Recent live predictions
- `GET /api/live/indicators` — Current technical indicator snapshot
- `GET /api/live/paper-trading` — Paper trading metrics, open position, and trade history
- `POST /api/live/paper-trading/reset` — Reset virtual paper trading account
- `POST /api/live/start` — Start background live market ingestion & prediction engine
- `POST /api/live/stop` — Stop background ingestion & prediction engine
- `GET /api/live/stream` — Server-Sent Events (SSE) real-time push stream

---

## Testing

Run the full automated test suite (uses isolated mock data in `tests/mock_provider.py`, never mixed with production):

```bash
.venv/bin/pytest -v tests/
```

Build & lint the React frontend:

```bash
cd frontend
npm run build
node node_modules/eslint/bin/eslint.js .
```

---

## Troubleshooting

- **Warmup says `0/210` or `Waiting for warmup`:** If using `swissquote`, it does not serve historical OHLC candles, so it builds candles from live ticks over time. Set `TWELVEDATA_API_KEY`, `OANDA_API_KEY`, or `FINNHUB_API_KEY` in `.env` for instant 210+ bar historical warmup.
- **Forex Market Weekend Closure:** Spot XAU/USD markets are closed from Friday ~22:00 UTC to Sunday ~22:00 UTC. During weekend closures, providers may not emit new live ticks until market open.
- **Rate Limits (HTTP 429):** The `MarketDataService` automatically backs off exponentially and switches to REST fallback when WebSocket streams drop.
- **Port Already In Use:** Configure `FLASK_PORT` in `.env` and `VITE_API_BASE_URL` in `frontend/.env` if changing port `5000`.

---

## File Inventory

### Created
- `backend/__init__.py`
- `backend/config.py`
- `backend/live_engine.py`
- `backend/paper_trading.py`
- `backend/market_data/__init__.py`
- `backend/market_data/models.py`
- `backend/market_data/candle_buffer.py`
- `backend/market_data/providers.py`
- `backend/market_data/service.py`
- `backend/features/__init__.py`
- `backend/features/feature_pipeline.py`
- `frontend/src/components/CandlestickChart.jsx`
- `frontend/src/components/LiveSection.jsx`
- `tests/__init__.py`
- `tests/mock_provider.py`
- `tests/test_market_data.py`
- `tests/test_feature_pipeline.py`
- `tests/test_ppo_and_live_engine.py`
- `tests/test_flask_api.py`
- `.env.example`
- `.gitignore`
- `README.md`

### Modified
- `backend/app.py` (upgraded with `/api/live/*` & SSE while preserving `/` and `/predict`)
- `backend/inference.py` (implemented `PPOInferenceEngine` using existing empty file)
- `backend/utils.py` (implemented UTC/validation helpers using existing empty file)
- `frontend/src/App.jsx` (added `<LiveSection />` while preserving historical demo section)
- `frontend/src/App.css` (extended existing dark-gold styling for live UI)
- `frontend/index.html` (updated page title)
- `frontend/package.json` & `frontend/package-lock.json` (added `lightweight-charts`)
- `requirements.txt` (added `requests`, `websocket-client`, `python-dotenv`, `pytest`)

### Preserved Untouched
- `models/ppo_xauusd_final.zip`
- `models/vec_normalize.pkl`
- `data/xauusd_2020_2026_prepared.csv`
- `env/gold_trading_env.py`
- `Module_3_PPO_Training.ipynb`
- `training/Mod3_(1).ipynb`
- `trade_log.csv`
- `run_app.ps1`
