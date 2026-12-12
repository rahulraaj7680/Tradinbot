import React, { useCallback, useEffect, useRef, useState } from 'react';
import axios from 'axios';
import CandlestickChart from './CandlestickChart';

const API_BASE = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:5000';

function formatUtc(isoStr) {
  if (!isoStr) return '—';
  const d = new Date(isoStr);
  if (Number.isNaN(d.getTime())) return isoStr;
  return d.toISOString().replace('T', ' ').slice(0, 19) + ' UTC';
}

function formatPrice(val, digits = 2) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return '—';
  return `$${Number(val).toFixed(digits)}`;
}

function LiveSection({ onLiveStatusSync }) {
  const [timeframe, setTimeframe] = useState('5m');
  const [provider, setProvider] = useState('auto');
  const [predictionMode, setPredictionMode] = useState('completed_candle');
  const [providersList, setProvidersList] = useState([]);

  const [status, setStatus] = useState(null);
  const [priceInfo, setPriceInfo] = useState(null);
  const [candles, setCandles] = useState([]);
  const [prediction, setPrediction] = useState(null);
  const [predictionHistory, setPredictionHistory] = useState([]);
  const [indicators, setIndicators] = useState(null);
  const [paperTrading, setPaperTrading] = useState(null);

  const [actionLoading, setActionLoading] = useState(false);
  const [error, setError] = useState(null);
  const eventSourceRef = useRef(null);

  const hydrateAll = useCallback(async () => {
    try {
      const [stRes, provRes, priceRes, candlesRes, predRes, histRes, indRes, paperRes] =
        await Promise.all([
          axios.get(`${API_BASE}/api/live/status`),
          axios.get(`${API_BASE}/api/live/providers`),
          axios.get(`${API_BASE}/api/live/price`),
          axios.get(`${API_BASE}/api/live/candles?limit=250`),
          axios.get(`${API_BASE}/api/live/prediction`),
          axios.get(`${API_BASE}/api/live/prediction/history?limit=25`),
          axios.get(`${API_BASE}/api/live/indicators`),
          axios.get(`${API_BASE}/api/live/paper-trading`),
        ]);

      setStatus(stRes.data);
      if (onLiveStatusSync) onLiveStatusSync(stRes.data);
      setProvidersList(provRes.data.providers || []);
      setPriceInfo(priceRes.data);
      setCandles(candlesRes.data.candles || []);
      setPrediction(predRes.data.prediction || null);
      setPredictionHistory(histRes.data.predictions || []);
      setIndicators(indRes.data.indicators || null);
      setPaperTrading(paperRes.data);
    } catch (err) {
      console.error('Failed to hydrate live dashboard:', err);
    }
  }, [onLiveStatusSync]);

  useEffect(() => {
    hydrateAll();

    const es = new EventSource(`${API_BASE}/api/live/stream`);
    eventSourceRef.current = es;

    es.addEventListener('status', (evt) => {
      try {
        const data = JSON.parse(evt.data);
        setStatus(data);
        if (onLiveStatusSync) onLiveStatusSync(data);
      } catch {
        // ignore malformed frame
      }
    });

    es.addEventListener('price', (evt) => {
      try {
        const data = JSON.parse(evt.data);
        setPriceInfo(data);
      } catch {
        // ignore
      }
    });

    es.addEventListener('candle', (evt) => {
      try {
        const newCandle = JSON.parse(evt.data);
        setCandles((prev) => {
          const idx = prev.findIndex((c) => c.time === newCandle.time);
          if (idx >= 0) {
            const updated = [...prev];
            updated[idx] = newCandle;
            return updated;
          }
          return [...prev, newCandle].slice(-250);
        });
      } catch {
        // ignore
      }
    });

    es.addEventListener('candles_bootstrap', (evt) => {
      try {
        const payload = JSON.parse(evt.data);
        if (Array.isArray(payload.candles)) {
          setCandles(payload.candles);
        }
      } catch {
        // ignore
      }
    });

    es.addEventListener('prediction', (evt) => {
      try {
        const pred = JSON.parse(evt.data);
        setPrediction(pred);
        if (pred.indicators) {
          setIndicators(pred.indicators);
        }
        setPredictionHistory((prev) => {
          const filtered = prev.filter((item) => item.id !== pred.id);
          return [pred, ...filtered].slice(0, 25);
        });
      } catch {
        // ignore
      }
    });

    es.addEventListener('paper_trading', (evt) => {
      try {
        setPaperTrading(JSON.parse(evt.data));
      } catch {
        // ignore
      }
    });

    // Periodic lightweight sync for warmup candle counts and chart backfill if needed
    const syncTimer = setInterval(() => {
      axios
        .get(`${API_BASE}/api/live/status`)
        .then((res) => {
          setStatus(res.data);
          if (onLiveStatusSync) onLiveStatusSync(res.data);
          const bufTotal = res.data?.market?.buffer?.total_candles || 0;
          if (bufTotal > 0) {
            setCandles((curr) => {
              if (curr.length < Math.min(bufTotal, 250)) {
                axios
                  .get(`${API_BASE}/api/live/candles?limit=250`)
                  .then((cRes) => setCandles(cRes.data.candles || []))
                  .catch(() => {});
              }
              return curr;
            });
          }
        })
        .catch(() => {});
    }, 5000);

    return () => {
      clearInterval(syncTimer);
      es.close();
      eventSourceRef.current = null;
    };
  }, [hydrateAll, onLiveStatusSync]);

  const handleStart = async () => {
    setActionLoading(true);
    setError(null);
    try {
      const res = await axios.post(`${API_BASE}/api/live/start`, {
        timeframe,
        provider,
        prediction_mode: predictionMode,
        deterministic: true,
      });
      setStatus(res.data);
      if (onLiveStatusSync) onLiveStatusSync(res.data);
      await hydrateAll();
    } catch (err) {
      const msg = err.response?.data?.error || 'Unable to start live prediction engine.';
      setError(msg);
    } finally {
      setActionLoading(false);
    }
  };

  const handleStop = async () => {
    setActionLoading(true);
    setError(null);
    try {
      const res = await axios.post(`${API_BASE}/api/live/stop`);
      setStatus(res.data);
      if (onLiveStatusSync) onLiveStatusSync(res.data);
    } catch (err) {
      setError(err.response?.data?.error || 'Unable to stop live prediction engine.');
    } finally {
      setActionLoading(false);
    }
  };

  const handleResetPaper = async () => {
    try {
      const res = await axios.post(`${API_BASE}/api/live/paper-trading/reset`);
      setPaperTrading(res.data);
    } catch (err) {
      setError(err.response?.data?.error || 'Unable to reset paper trading account.');
    }
  };

  const engineRunning = Boolean(status?.engine_running);
  const market = status?.market || {};
  const connStatus = market.connection_status || 'disconnected';
  const providerMeta = market.provider;
  const modelMeta = status?.model || {};
  const tick = priceInfo?.tick || market.latest_tick;
  const priceDelta = priceInfo?.price_delta ?? market.price_delta;
  const priceDeltaPct = priceInfo?.price_delta_pct ?? market.price_delta_pct;
  const closedCandles = market.buffer?.closed_candles ?? 0;
  const warmupRequired = market.warmup_required ?? 210;
  const warmupReady = Boolean(market.warmup_ready);

  const predictionUpdateStatus = !engineRunning
    ? 'Stopped'
    : !warmupReady
      ? `Warming up (${closedCandles}/${warmupRequired} closed candles)`
      : predictionMode === 'intrabar'
        ? 'Active • Intrabar Mode'
        : 'Active • On Completed Candle';

  const activeTimeframe = status?.timeframe || timeframe;

  return (
    <section className="live-section">
      <div className="section-title-row">
        <div>
          <h2>LIVE MARKET / LIVE PREDICTION</h2>
          <p className="section-subtitle">
            Real-Time XAUUSD Market Ingestion &amp; Risk-Aware PPO Inference Engine
          </p>
        </div>
        <div className="live-status-pills">
          <span className={`conn-pill ${connStatus}`}>
            <span className="pulse-dot" />
            Feed: {connStatus.toUpperCase()}
          </span>
          <span className={`conn-pill ${modelMeta.loaded ? 'connected' : 'error'}`}>
            Model: {modelMeta.loaded ? `${modelMeta.model_version}` : 'Not Loaded'}
          </span>
          <span className="conn-pill neutral">
            {providerMeta
              ? `${providerMeta.display_name} (${providerMeta.feed_type})`
              : `Provider: ${provider.toUpperCase()}`}
          </span>
        </div>
      </div>

      {/* Control Panel */}
      <div className="card live-controls-card">
        <div className="live-controls-grid">
          <div className="form-group">
            <label htmlFor="live-timeframe">Timeframe</label>
            <select
              id="live-timeframe"
              value={timeframe}
              disabled={engineRunning}
              onChange={(e) => setTimeframe(e.target.value)}
            >
              <option value="1m">1 Minute (1m)</option>
              <option value="5m">5 Minutes (5m)</option>
              <option value="15m">15 Minutes (15m)</option>
              <option value="1h">1 Hour (1h)</option>
            </select>
          </div>

          <div className="form-group">
            <label htmlFor="live-provider">Market Data Provider</label>
            <select
              id="live-provider"
              value={provider}
              disabled={engineRunning}
              onChange={(e) => setProvider(e.target.value)}
            >
              <option value="auto">Auto (Best Configured)</option>
              {providersList.map((p) => (
                <option key={p.name} value={p.name}>
                  {p.display_name} {p.configured ? '✓' : '(Key Required)'}
                </option>
              ))}
            </select>
          </div>

          <div className="form-group">
            <label htmlFor="live-mode">Prediction Trigger</label>
            <select
              id="live-mode"
              value={predictionMode}
              disabled={engineRunning}
              onChange={(e) => setPredictionMode(e.target.value)}
            >
              <option value="completed_candle">Completed Candle (Default)</option>
              <option value="intrabar">Intrabar (Continuous)</option>
            </select>
          </div>

          <div className="live-button-group">
            <button
              type="button"
              className="btn-predict"
              onClick={handleStart}
              disabled={actionLoading || engineRunning}
            >
              {actionLoading && !engineRunning ? 'Starting...' : 'Start Live Prediction'}
            </button>
            <button
              type="button"
              className="btn-stop"
              onClick={handleStop}
              disabled={actionLoading || !engineRunning}
            >
              Stop Live Prediction
            </button>
          </div>
        </div>

        <div className="live-meta-strip">
          <span>
            <strong>Prediction Status:</strong> {predictionUpdateStatus}
          </span>
          <span>
            <strong>Active Timeframe:</strong> {activeTimeframe}
          </span>
          <span>
            <strong>Transport:</strong> {market.active_transport || 'none'}
          </span>
          <span>
            <strong>VecNormalize:</strong> {modelMeta.vec_norm_loaded ? 'Frozen Inference Stats' : 'Not Loaded'}
          </span>
        </div>
      </div>

      {(error || market.last_error) && (
        <div className="error-message card" role="alert">
          <strong>Live Feed Alert:</strong> {error || market.last_error}
        </div>
      )}

      {/* Live Price + Latest PPO Prediction Hero Row */}
      <div className="results-grid">
        <div className="card live-price-card">
          <div className="card-header-inline">
            <span className="label">Live XAUUSD Spot Price</span>
            <span className="meta-tag">{tick?.feed_type || 'Waiting for feed'}</span>
          </div>
          <div className="live-price-row">
            <span className="live-price-value">{formatPrice(tick?.price, 2)}</span>
            {priceDelta !== null && priceDelta !== undefined && (
              <span className={`delta-badge ${priceDelta >= 0 ? 'profit' : 'loss'}`}>
                {priceDelta >= 0 ? '+' : ''}
                {Number(priceDelta).toFixed(2)} ({priceDeltaPct >= 0 ? '+' : ''}
                {Number(priceDeltaPct || 0).toFixed(3)}%)
              </span>
            )}
          </div>
          <div className="signal-details">
            <div className="detail-item">
              <span className="label">Bid / Ask</span>
              <span className="value">
                {tick?.bid && tick?.ask ? `${tick.bid.toFixed(2)} / ${tick.ask.toFixed(2)}` : '—'}
              </span>
            </div>
            <div className="detail-item">
              <span className="label">Last Tick (UTC)</span>
              <span className="value small-mono">{formatUtc(tick?.timestamp_utc)}</span>
            </div>
          </div>
          <div className="signal-details">
            <div className="detail-item">
              <span className="label">Buffer / Warmup</span>
              <span className="value">
                {closedCandles} / {warmupRequired} candles
              </span>
            </div>
            <div className="detail-item">
              <span className="label">Reconnects / Gaps</span>
              <span className="value">
                {market.reconnect_attempts ?? 0} / {market.buffer?.gap_count ?? 0}
              </span>
            </div>
          </div>
        </div>

        <div className={`card signal-card ${(prediction?.signal || 'hold').toLowerCase()}`}>
          <div className="card-header-inline">
            <span className="label">Latest PPO Prediction ({activeTimeframe})</span>
            <span className="meta-tag">
              {prediction ? (prediction.deterministic ? 'Deterministic Policy' : 'Stochastic') : 'Pending'}
            </span>
          </div>
          <div className="signal-header">
            <span className="signal-value">{prediction?.signal || 'WAITING'}</span>
            <span className="small-mono muted">
              Predicted: {formatUtc(prediction?.timestamp_utc)}
            </span>
          </div>

          {prediction?.action_probabilities ? (
            <div className="probs-section">
              <span className="label">Policy Action Probabilities (Real Actor Distribution)</span>
              <div className="probs-grid">
                {['BUY', 'HOLD', 'SELL'].map((act) => {
                  const pct = ((prediction.action_probabilities[act] || 0) * 100).toFixed(1);
                  return (
                    <div key={act} className="prob-item">
                      <div className="prob-label-row">
                        <span>{act}</span>
                        <span>{pct}%</span>
                      </div>
                      <div className="prob-bar-track">
                        <div
                          className={`prob-bar-fill ${act.toLowerCase()}`}
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          ) : (
            <p className="muted small-note">
              {engineRunning && !warmupReady
                ? `Collecting ${warmupRequired} closed candles before first PPO inference (no fake signals).`
                : 'Policy probabilities will appear once the PPO model evaluates a valid candle.'}
            </p>
          )}

          <div className="signal-details">
            <div className="detail-item">
              <span className="label">Price at Prediction</span>
              <span className="value">{formatPrice(prediction?.price, 2)}</span>
            </div>
            <div className="detail-item">
              <span className="label">Model / Trigger</span>
              <span className="value small-mono">
                {prediction ? `${prediction.model_version} (${prediction.prediction_mode})` : '—'}
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Interactive Candlestick Chart */}
      <div className="card chart-card">
        <div className="card-header-inline">
          <h3>Live XAUUSD Candlestick Chart ({activeTimeframe} • UTC)</h3>
          <span className="meta-tag">{candles.length} candles loaded</span>
        </div>
        <CandlestickChart
          candles={candles}
          predictions={predictionHistory}
          timeframe={activeTimeframe}
        />
      </div>

      {/* Market Indicators */}
      <div className="card indicators-card">
        <div className="card-header-inline">
          <h3>Live Technical Indicators</h3>
          <span className="meta-tag">
            {indicators ? `Session: ${indicators.session_name}` : 'Awaiting warmup'}
          </span>
        </div>
        {indicators ? (
          <div className="indicators-grid">
            <div className="ind-box">
              <span className="label">RSI (14 / 21)</span>
              <span className="value">{indicators.rsi_14} / {indicators.rsi_21}</span>
            </div>
            <div className="ind-box">
              <span className="label">EMA (9 / 20)</span>
              <span className="value">{indicators.ema_9} / {indicators.ema_20}</span>
            </div>
            <div className="ind-box">
              <span className="label">EMA (50 / 200)</span>
              <span className="value">{indicators.ema_50} / {indicators.ema_200}</span>
            </div>
            <div className="ind-box">
              <span className="label">MACD / Signal</span>
              <span className="value">{indicators.macd} / {indicators.macd_signal}</span>
            </div>
            <div className="ind-box">
              <span className="label">MACD Histogram</span>
              <span className={`value ${indicators.macd_histogram >= 0 ? 'profit' : 'loss'}`}>
                {indicators.macd_histogram}
              </span>
            </div>
            <div className="ind-box">
              <span className="label">ATR (14)</span>
              <span className="value">{indicators.atr}</span>
            </div>
            <div className="ind-box">
              <span className="label">Bollinger (L / M / U)</span>
              <span className="value small-mono">
                {indicators.bb_lower} / {indicators.bb_middle} / {indicators.bb_upper}
              </span>
            </div>
            <div className="ind-box">
              <span className="label">Volatility (5 / 20)</span>
              <span className="value small-mono">
                {indicators.volatility_5} / {indicators.volatility_20}
              </span>
            </div>
            <div className="ind-box">
              <span className="label">Momentum / Log Ret</span>
              <span className="value small-mono">
                {indicators.momentum_1m} / {indicators.log_returns}
              </span>
            </div>
            <div className="ind-box">
              <span className="label">MTF Trend (15m / 1h)</span>
              <span className="value">
                {indicators.trend_15m ? 'BULL' : 'BEAR'} / {indicators.trend_1h ? 'BULL' : 'BEAR'}
              </span>
            </div>
          </div>
        ) : (
          <p className="muted small-note">
            Indicators will populate once {warmupRequired} valid candles are buffered.
          </p>
        )}
      </div>

      {/* Paper Trading Module */}
      <div className="card paper-card">
        <div className="card-header-inline">
          <div>
            <h3>Paper Trading Performance (Simulation Only)</h3>
            <span className="muted small-note">
              Virtual execution with realistic spread/slippage &amp; ATR stop-loss — no real orders.
            </span>
          </div>
          <button type="button" className="btn-secondary" onClick={handleResetPaper}>
            Reset Paper Account
          </button>
        </div>

        {paperTrading && (
          <>
            <div className="metrics-grid four-col">
              <div className="metric-item">
                <span className="label">Virtual Equity</span>
                <span className="value">{formatPrice(paperTrading.equity, 2)}</span>
              </div>
              <div className="metric-item">
                <span className="label">Realized / Unrealized</span>
                <span className={`value ${paperTrading.total_pnl >= 0 ? 'profit' : 'loss'}`}>
                  {formatPrice(paperTrading.realized_pnl, 2)} / {formatPrice(paperTrading.unrealized_pnl, 2)}
                </span>
              </div>
              <div className="metric-item">
                <span className="label">Win Rate ({paperTrading.total_trades} trades)</span>
                <span className="value">{paperTrading.win_rate_pct}%</span>
              </div>
              <div className="metric-item">
                <span className="label">Max DD / Profit Factor</span>
                <span className="value warning">
                  {paperTrading.max_drawdown_pct}% /{' '}
                  {paperTrading.profit_factor === null ? '∞' : paperTrading.profit_factor}
                </span>
              </div>
            </div>

            {paperTrading.open_position && (
              <div className="open-position-banner">
                <strong>Open Virtual {paperTrading.open_position.side}</strong> @{' '}
                {formatPrice(paperTrading.open_position.entry_price, 2)} • Size:{' '}
                {paperTrading.open_position.position_size} • SL:{' '}
                {formatPrice(paperTrading.open_position.stop_loss, 2)} • TP:{' '}
                {formatPrice(paperTrading.open_position.take_profit, 2)} • Unrealized:{' '}
                <span className={paperTrading.open_position.unrealized_pnl >= 0 ? 'profit' : 'loss'}>
                  {formatPrice(paperTrading.open_position.unrealized_pnl, 2)}
                </span>
              </div>
            )}

            {paperTrading.risk_halted && (
              <div className="risk-alert" style={{ marginTop: '1rem' }}>
                Risk Limit Reached: Max Drawdown exceeded {paperTrading.max_drawdown_limit_pct}%. New paper entries halted.
              </div>
            )}

            {paperTrading.trades && paperTrading.trades.length > 0 && (
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Side</th>
                      <th>Entry (UTC)</th>
                      <th>Exit (UTC)</th>
                      <th>Entry</th>
                      <th>Exit</th>
                      <th>Reason</th>
                      <th>Net P&amp;L</th>
                    </tr>
                  </thead>
                  <tbody>
                    {paperTrading.trades.slice(0, 10).map((t) => (
                      <tr key={t.id}>
                        <td>
                          <span className={`pill-small ${t.side === 'LONG' ? 'buy' : 'sell'}`}>
                            {t.side}
                          </span>
                        </td>
                        <td className="small-mono">{formatUtc(t.entry_time_utc)}</td>
                        <td className="small-mono">{formatUtc(t.exit_time_utc)}</td>
                        <td>{formatPrice(t.entry_price, 2)}</td>
                        <td>{formatPrice(t.exit_price, 2)}</td>
                        <td>{t.reason}</td>
                        <td className={t.net_pnl >= 0 ? 'profit' : 'loss'}>
                          {formatPrice(t.net_pnl, 2)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </>
        )}
      </div>

      {/* Recent Prediction History */}
      <div className="card history-card">
        <div className="card-header-inline">
          <h3>Recent Live Prediction History</h3>
          <span className="meta-tag">{predictionHistory.length} records</span>
        </div>
        {predictionHistory.length > 0 ? (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Predicted (UTC)</th>
                  <th>Candle (UTC)</th>
                  <th>TF</th>
                  <th>Price</th>
                  <th>Signal</th>
                  <th>Policy Probs (H / B / S)</th>
                  <th>Provider</th>
                  <th>Model</th>
                </tr>
              </thead>
              <tbody>
                {predictionHistory.map((item) => (
                  <tr key={item.id}>
                    <td className="small-mono">{formatUtc(item.timestamp_utc)}</td>
                    <td className="small-mono">{formatUtc(item.candle_timestamp_utc)}</td>
                    <td>{item.timeframe}</td>
                    <td>{formatPrice(item.price, 2)}</td>
                    <td>
                      <span className={`pill-small ${item.signal.toLowerCase()}`}>{item.signal}</span>
                    </td>
                    <td className="small-mono">
                      {item.action_probabilities
                        ? `${(item.action_probabilities.HOLD * 100).toFixed(0)}% / ${(item.action_probabilities.BUY * 100).toFixed(0)}% / ${(item.action_probabilities.SELL * 100).toFixed(0)}%`
                        : '—'}
                    </td>
                    <td>{item.provider}</td>
                    <td className="small-mono">{item.model_version}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="muted small-note">No live predictions recorded yet.</p>
        )}
      </div>
    </section>
  );
}

export default LiveSection;
