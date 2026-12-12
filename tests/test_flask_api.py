"""Tests for Phase 6: Flask REST APIs, duplicate-start guard, SSE stream, and legacy /predict."""

import time
import pytest

from backend.app import create_app
from backend.config import AppConfig
from backend.inference import PPOInferenceEngine
from backend.live_engine import LivePredictionEngine
from backend.paper_trading import PaperTradingEngine
from tests.mock_provider import MockMarketDataProvider, generate_synthetic_candles


@pytest.fixture
def flask_test_client(tmp_path):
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
    app = create_app(config=cfg, inference_engine=inf, live_engine=live, load_model_on_init=False)
    app.config["TESTING"] = True
    yield app.test_client(), live
    if live.is_running():
        live.stop()


def test_legacy_and_live_api_endpoints(flask_test_client):
    client, live = flask_test_client

    # Legacy root & /predict still work
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert r_root.get_json()["model_loaded"] is True

    r_legacy = client.post("/predict", json={"timeframe": "1h"})
    assert r_legacy.status_code == 200
    assert r_legacy.get_json()["signal"] in ("HOLD", "BUY", "SELL")

    # Live status & providers
    r_prov = client.get("/api/live/providers")
    assert r_prov.status_code == 200
    names = {p["name"] for p in r_prov.get_json()["providers"]}
    assert {"twelvedata", "finnhub", "oanda", "swissquote"}.issubset(names)

    r_status = client.get("/api/live/status")
    assert r_status.status_code == 200
    assert r_status.get_json()["engine_running"] is False

    # Start using mock provider directly via live.start for offline deterministic API verification
    hist = generate_synthetic_candles(count=220, timeframe="5m")
    live.start(timeframe="5m", provider_instance=MockMarketDataProvider(historical_candles=hist))
    try:
        # Wait briefly for initial warmup evaluation
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if live.get_latest_prediction() is not None:
                break
            time.sleep(0.1)

        # Duplicate start via POST /api/live/start must return 409 Conflict
        r_dup = client.post("/api/live/start", json={"timeframe": "5m", "provider": "swissquote"})
        assert r_dup.status_code == 409

        r_price = client.get("/api/live/price")
        assert r_price.status_code == 200
        assert r_price.get_json()["available"] is True

        r_candles = client.get("/api/live/candles?limit=50")
        assert r_candles.status_code == 200
        assert r_candles.get_json()["count"] == 50

        r_pred = client.get("/api/live/prediction")
        assert r_pred.status_code == 200
        pred_data = r_pred.get_json()
        assert pred_data["available"] is True
        assert pred_data["prediction"]["signal"] in ("HOLD", "BUY", "SELL")

        r_hist = client.get("/api/live/prediction/history")
        assert r_hist.status_code == 200
        assert r_hist.get_json()["count"] >= 1

        r_ind = client.get("/api/live/indicators")
        assert r_ind.status_code == 200
        assert r_ind.get_json()["available"] is True

        r_paper = client.get("/api/live/paper-trading")
        assert r_paper.status_code == 200
        assert r_paper.get_json()["paper_trading_only"] is True

        r_reset = client.post("/api/live/paper-trading/reset")
        assert r_reset.status_code == 200
        assert r_reset.get_json()["total_trades"] == 0
    finally:
        r_stop = client.post("/api/live/stop")
        assert r_stop.status_code == 200
        assert r_stop.get_json()["engine_running"] is False


def test_sse_stream_emits_initial_status(flask_test_client):
    client, _live = flask_test_client
    resp = client.get("/api/live/stream", buffered=False)
    assert resp.status_code == 200
    assert resp.mimetype == "text/event-stream"
    first_chunk = next(resp.response).decode("utf-8")
    assert "event: status" in first_chunk
    resp.close()
