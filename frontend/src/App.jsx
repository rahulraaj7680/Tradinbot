import React, { useCallback, useState } from 'react';
import axios from 'axios';
import './App.css';
import LiveSection from './components/LiveSection';

const API_BASE = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:5000';

function App() {
  const [timeframe, setTimeframe] = useState('1h');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [backendStatus, setBackendStatus] = useState('Checking...');
  const [liveBadge, setLiveBadge] = useState('LIVE: STANDBY');

  // Check backend status on load
  React.useEffect(() => {
    const checkStatus = async () => {
      try {
        await axios.get(`${API_BASE}/`);
        setBackendStatus('Online');
      } catch {
        setBackendStatus('Offline');
      }
    };
    checkStatus();
  }, []);

  const handleLiveStatusSync = useCallback((liveStatus) => {
    if (!liveStatus) return;
    if (liveStatus.engine_running) {
      const conn = liveStatus.market?.connection_status || 'connecting';
      setLiveBadge(`LIVE: ${conn.toUpperCase()}`);
    } else {
      setLiveBadge('LIVE: STANDBY');
    }
  }, []);

  const getSignal = async () => {
    setLoading(true);
    setError(null);
    try {
      const response = await axios.post(`${API_BASE}/predict`, { timeframe });
      setResult(response.data);
    } catch (err) {
      setError(`Failed to fetch signal. Make sure the backend is running at ${API_BASE}`);
      console.error(err);
    }
    setLoading(false);
  };

  return (
    <div className="app-container">
      <header className="header">
        <h1>XAUUSD <span>PPO TRADER</span></h1>
        <div className="header-badges">
          <div className={`status-badge ${liveBadge.includes('CONNECTED') ? 'online' : ''}`}>
            {liveBadge}
          </div>
          <div className={`status-badge ${backendStatus.toLowerCase()}`}>
            API: {backendStatus}
          </div>
        </div>
      </header>

      <main className="main-content">
        {/* Primary Live Market & PPO Prediction Section */}
        <LiveSection onLiveStatusSync={handleLiveStatusSync} />

        {/* Preserved Historical Backtest / Demo Section */}
        <section className="historical-section">
          <div className="section-title-row">
            <div>
              <h2>HISTORICAL DATASET ANALYSIS (DEMO)</h2>
              <p className="section-subtitle">
                Original historical CSV evaluation endpoint (/predict) preserved for research comparison
              </p>
            </div>
            <div className="status-badge">HISTORICAL DEMO</div>
          </div>

          <section className="control-panel card">
            <h3>Historical Configuration</h3>
            <div className="form-group">
              <label>Timeframe</label>
              <select value={timeframe} onChange={(e) => setTimeframe(e.target.value)}>
                <option value="1m">1 Minute</option>
                <option value="5m">5 Minutes</option>
                <option value="15m">15 Minutes</option>
                <option value="1h">1 Hour</option>
              </select>
            </div>
            <button
              className={`btn-predict ${loading ? 'loading' : ''}`}
              onClick={getSignal}
              disabled={loading}
            >
              {loading ? 'Analyzing...' : 'Get Historical Signal'}
            </button>
          </section>

          {error && <div className="error-message card">{error}</div>}

          {result && (
            <div className="results-grid">
              <section className={`signal-card card ${result?.signal?.toLowerCase()}`}>
                <div className="signal-header">
                  <span className="label">Historical Sample Signal</span>
                  <span className="signal-value">{result?.signal}</span>
                </div>
                <div className="signal-details">
                  <div className="detail-item">
                    <span className="label">Price</span>
                    <span className="value">${result?.price?.toFixed(2)}</span>
                  </div>
                  <div className="detail-item">
                    <span className="label">Pos. Size</span>
                    <span className="value">{result?.position_size}</span>
                  </div>
                </div>
                <div className="tp-sl-container">
                  <div className="tp-box">
                    <span className="label">Take Profit</span>
                    <span className="value">${result?.take_profit?.toFixed(2)}</span>
                  </div>
                  <div className="sl-box">
                    <span className="label">Stop Loss</span>
                    <span className="value">${result?.stop_loss?.toFixed(2)}</span>
                  </div>
                </div>
                {result?.risk_alert && (
                  <div className="risk-alert">
                    ⚠️ {result.risk_alert}
                  </div>
                )}
              </section>

              <section className="metrics-card card">
                <h3>Historical Demo Metrics</h3>
                <div className="metrics-grid">
                  <div className="metric-item">
                    <span className="label">Cumulative PnL</span>
                    <span className={`value ${result?.pnl >= 0 ? 'profit' : 'loss'}`}>
                      ${result?.pnl?.toFixed(2)}
                    </span>
                  </div>
                  <div className="metric-item">
                    <span className="label">Win Rate</span>
                    <span className="value">{result?.win_rate}</span>
                  </div>
                  <div className="metric-item">
                    <span className="label">Max Drawdown</span>
                    <span className="value warning">{result?.max_drawdown}</span>
                  </div>
                  <div className="metric-item">
                    <span className="label">Sharpe Ratio</span>
                    <span className="value">{result?.sharpe}</span>
                  </div>
                </div>
              </section>
            </div>
          )}
        </section>
      </main>

      <footer className="footer">
        XAUUSD PPO Research &amp; Paper Trading Platform • No Real-Money Execution
      </footer>
    </div>
  );
}

export default App;
