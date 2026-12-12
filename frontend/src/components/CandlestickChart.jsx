import React, { useEffect, useRef } from 'react';
import {
  CandlestickSeries,
  ColorType,
  createChart,
  createSeriesMarkers,
} from 'lightweight-charts';

function CandlestickChart({ candles, predictions, timeframe }) {
  const containerRef = useRef(null);
  const chartRef = useRef(null);
  const seriesRef = useRef(null);
  const markersPluginRef = useRef(null);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return undefined;

    const chart = createChart(container, {
      layout: {
        background: { type: ColorType.Solid, color: '#0d1117' },
        textColor: '#8b949e',
      },
      grid: {
        vertLines: { color: '#1f242c' },
        horzLines: { color: '#1f242c' },
      },
      crosshair: {
        vertLine: { color: '#d4af37', width: 1, style: 2 },
        horzLine: { color: '#d4af37', width: 1, style: 2 },
      },
      rightPriceScale: {
        borderColor: '#30363d',
      },
      timeScale: {
        borderColor: '#30363d',
        timeVisible: true,
        secondsVisible: timeframe === '1m',
      },
      width: container.clientWidth,
      height: 360,
    });

    const candleSeries = chart.addSeries(CandlestickSeries, {
      upColor: '#238636',
      downColor: '#da3633',
      borderVisible: false,
      wickUpColor: '#3fb950',
      wickDownColor: '#f85149',
    });

    const markersPlugin = createSeriesMarkers(candleSeries, []);

    chartRef.current = chart;
    seriesRef.current = candleSeries;
    markersPluginRef.current = markersPlugin;

    const observer = new ResizeObserver((entries) => {
      for (const entry of entries) {
        if (entry.contentRect.width > 0) {
          chart.applyOptions({ width: entry.contentRect.width });
        }
      }
    });
    observer.observe(container);

    return () => {
      observer.disconnect();
      chart.remove();
      chartRef.current = null;
      seriesRef.current = null;
      markersPluginRef.current = null;
    };
  }, [timeframe]);

  useEffect(() => {
    if (!seriesRef.current) return;
    if (!candles || candles.length === 0) {
      seriesRef.current.setData([]);
      if (markersPluginRef.current) {
        markersPluginRef.current.setMarkers([]);
      }
      return;
    }

    // Deduplicate and ensure strictly ascending unix timestamps for lightweight-charts
    const byTime = new Map();
    for (const c of candles) {
      if (typeof c.time === 'number' && Number.isFinite(c.open) && Number.isFinite(c.close)) {
        byTime.set(c.time, {
          time: c.time,
          open: c.open,
          high: c.high,
          low: c.low,
          close: c.close,
        });
      }
    }
    const sortedData = Array.from(byTime.values()).sort((a, b) => a.time - b.time);
    seriesRef.current.setData(sortedData);

    if (markersPluginRef.current && predictions && predictions.length > 0) {
      const candleTimes = new Set(sortedData.map((d) => d.time));
      const markers = [];
      for (const p of predictions) {
        if (!p.candle_timestamp_utc || p.timeframe !== timeframe) continue;
        if (p.signal !== 'BUY' && p.signal !== 'SELL') continue;
        const t = Math.floor(new Date(p.candle_timestamp_utc).getTime() / 1000);
        if (!candleTimes.has(t)) continue;
        markers.push({
          time: t,
          position: p.signal === 'BUY' ? 'belowBar' : 'aboveBar',
          color: p.signal === 'BUY' ? '#3fb950' : '#f85149',
          shape: p.signal === 'BUY' ? 'arrowUp' : 'arrowDown',
          text: p.signal,
        });
      }
      markers.sort((a, b) => a.time - b.time);
      markersPluginRef.current.setMarkers(markers);
    }
  }, [candles, predictions, timeframe]);

  return (
    <div className="chart-wrapper">
      <div ref={containerRef} className="chart-canvas" />
      {(!candles || candles.length === 0) && (
        <div className="chart-empty-overlay">
          Start Live Prediction to stream XAUUSD candlesticks
        </div>
      )}
    </div>
  );
}

export default CandlestickChart;
