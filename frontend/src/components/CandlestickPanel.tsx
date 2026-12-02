import { useEffect, useMemo, useRef } from 'react';
import {
  CandlestickSeries,
  ColorType,
  createChart,
  createSeriesMarkers,
  type CandlestickData,
  type IChartApi,
  type ISeriesApi,
  type ISeriesMarkersPluginApi,
  type SeriesMarker,
  type Time,
  type UTCTimestamp,
} from 'lightweight-charts';
import { Eye } from 'lucide-react';
import type { BotSummary, CandleBar, TradeEvent } from '../types/telemetry';
import { formatFixed } from '../utils/format';

interface CandlestickPanelProps {
  candles: CandleBar[];
  activeSymbol?: string;
  activeTimeframe?: string;
  recentTrades: TradeEvent[];
  focusedBotTrades?: TradeEvent[];
  leaderboard: BotSummary[];
  allBots: BotSummary[];
  selectedBotId: string | null;
  onSelectBotId: (botId: string | null) => void;
  onInspectBotId: (botId: string) => void;
}

const MAX_CACHED_TRADES_PER_BOT = 240;

function tradeKey(t: TradeEvent): string {
  return `${t.bot_id}:${t.step_idx}:${t.ts_ms}:${t.event_type}:${t.side}:${t.price.toFixed(6)}`;
}

function mergeTrades(existing: TradeEvent[], incoming: TradeEvent[]): TradeEvent[] {
  const byKey = new Map<string, TradeEvent>();
  for (const t of existing) {
    byKey.set(tradeKey(t), t);
  }
  for (const t of incoming) {
    byKey.set(tradeKey(t), t);
  }
  const merged = Array.from(byKey.values()).sort(
    (a, b) => a.ts_ms - b.ts_ms || a.step_idx - b.step_idx,
  );
  if (merged.length > MAX_CACHED_TRADES_PER_BOT) {
    return merged.slice(merged.length - MAX_CACHED_TRADES_PER_BOT);
  }
  return merged;
}

export function CandlestickPanel({
  candles,
  activeSymbol,
  activeTimeframe = '1m',
  recentTrades,
  focusedBotTrades,
  leaderboard,
  allBots,
  selectedBotId,
  onSelectBotId,
  onInspectBotId,
}: CandlestickPanelProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const seriesRef = useRef<ISeriesApi<'Candlestick'> | null>(null);
  const markersPluginRef = useRef<ISeriesMarkersPluginApi<Time> | null>(null);
  const liveBotTradesRef = useRef<Map<string, TradeEvent[]>>(new Map());

  const activeBot = useMemo(() => {
    const pool = leaderboard.length > 0 ? leaderboard : allBots;
    if (selectedBotId) {
      return allBots.find((b) => b.bot_id === selectedBotId) ?? pool[0] ?? null;
    }
    return pool[0] ?? null;
  }, [allBots, leaderboard, selectedBotId]);

  const candleData: CandlestickData<UTCTimestamp>[] = useMemo(() => {
    return candles
      .filter(
        (c) =>
          Number.isFinite(c.ts_ms) &&
          c.ts_ms > 0 &&
          Number.isFinite(c.open) &&
          Number.isFinite(c.high) &&
          Number.isFinite(c.low) &&
          Number.isFinite(c.close),
      )
      .map((c) => ({
        time: Math.floor(c.ts_ms / 1000) as UTCTimestamp,
        open: c.open,
        high: c.high,
        low: c.low,
        close: c.close,
      }));
  }, [candles]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const chart = createChart(el, {
      layout: {
        background: { type: ColorType.Solid, color: '#0f172a' },
        textColor: '#cbd5e1',
      },
      grid: {
        vertLines: { color: 'rgba(148, 163, 184, 0.12)' },
        horzLines: { color: 'rgba(148, 163, 184, 0.12)' },
      },
      crosshair: { mode: 0 },
      rightPriceScale: { borderColor: 'rgba(148, 163, 184, 0.25)' },
      timeScale: {
        borderColor: 'rgba(148, 163, 184, 0.25)',
        timeVisible: true,
        secondsVisible: false,
      },
      width: el.clientWidth || 640,
      height: el.clientHeight || 340,
    });

    const candleSeries = chart.addSeries(CandlestickSeries, {
      upColor: '#22c55e',
      downColor: '#ef4444',
      borderVisible: false,
      wickUpColor: '#22c55e',
      wickDownColor: '#ef4444',
    });

    chartRef.current = chart;
    seriesRef.current = candleSeries;

    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const { width, height } = entry.contentRect;
        if (width > 0 && height > 0) {
          chart.applyOptions({ width: Math.floor(width), height: Math.floor(height) });
        }
      }
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
      markersPluginRef.current?.detach();
      markersPluginRef.current = null;
      chart.remove();
      chartRef.current = null;
      seriesRef.current = null;
    };
  }, []);

  useEffect(() => {
    const series = seriesRef.current;
    if (!series) return;

    series.setData(candleData);
    if (candleData.length === 0) {
      markersPluginRef.current?.detach();
      markersPluginRef.current = null;
      return;
    }

    const minTime = Number(candleData[0].time);
    const maxTime = Number(candleData[candleData.length - 1].time);
    const targetId = activeBot?.bot_id;

    // Continuously merge BOTH hydrated bot history AND real-time 12 Hz WebSocket trades
    const cache = liveBotTradesRef.current;
    if (targetId) {
      const prevCached = cache.get(targetId) ?? [];
      const incomingForTarget: TradeEvent[] = [];
      if (focusedBotTrades && focusedBotTrades.length > 0) {
        for (const t of focusedBotTrades) {
          if (t.bot_id === targetId) incomingForTarget.push(t);
        }
      }
      for (const t of recentTrades) {
        if (t.bot_id === targetId) incomingForTarget.push(t);
      }
      if (incomingForTarget.length > 0) {
        cache.set(targetId, mergeTrades(prevCached, incomingForTarget));
      }
      // Keep cache map bounded across long sessions
      if (cache.size > 32) {
        const oldestKey = cache.keys().next().value;
        if (oldestKey && oldestKey !== targetId) {
          cache.delete(oldestKey);
        }
      }
    }

    const rawTrades = targetId ? (cache.get(targetId) ?? []) : recentTrades.slice(-20);

    // Filter strictly to current active symbol & visible candle window (no clamping onto minTime)
    const visibleTrades = rawTrades.filter((t) => {
      if (activeSymbol && t.symbol && t.symbol !== activeSymbol) {
        return false;
      }
      const sec = Math.floor(t.ts_ms / 1000);
      return sec >= minTime && sec <= maxTime;
    });

    const markers: SeriesMarker<Time>[] = visibleTrades
      .map((t) => {
        const barSec = Math.floor(t.ts_ms / 1000) as UTCTimestamp;
        const isOpen = t.event_type === 'open';
        if (isOpen) {
          const isLong = t.side >= 0;
          return {
            time: barSec,
            position: isLong ? 'belowBar' : 'aboveBar',
            color: isLong ? '#22c55e' : '#ef4444',
            shape: isLong ? 'arrowUp' : 'arrowDown',
            text: isLong ? 'LONG' : 'SHORT',
          } satisfies SeriesMarker<Time>;
        }
        const label =
          t.event_type === 'sl'
            ? 'SL'
            : t.event_type === 'tp'
              ? 'TP'
              : t.event_type === 'liquidation'
                ? 'LIQ'
                : 'EXIT';
        return {
          time: barSec,
          position: t.side >= 0 ? 'aboveBar' : 'belowBar',
          color: t.realized_pnl >= 0 ? '#38bdf8' : '#f59e0b',
          shape: 'circle',
          text: label,
        } satisfies SeriesMarker<Time>;
      })
      .sort((a, b) => Number(a.time) - Number(b.time));

    markersPluginRef.current?.detach();
    markersPluginRef.current = createSeriesMarkers(series, markers);
  }, [activeBot?.bot_id, activeSymbol, candleData, focusedBotTrades, recentTrades]);

  const selectableBots = useMemo(() => {
    const base = leaderboard.length > 0 ? leaderboard : allBots.slice(0, 12);
    if (selectedBotId && !base.some((b) => b.bot_id === selectedBotId)) {
      const found = allBots.find((b) => b.bot_id === selectedBotId);
      if (found) return [found, ...base];
    }
    return base;
  }, [allBots, leaderboard, selectedBotId]);

  return (
    <section
      className="panel chart-panel"
      aria-label={`Grafico candele ${activeTimeframe} e operazioni top bot`}
    >
      <div className="panel-header">
        <div>
          <h2>Grafico Live {activeTimeframe} &amp; Segnali Bot</h2>
          <p className="panel-sub">
            {activeBot
              ? `Focus: ${activeBot.bot_id} (${activeBot.breed}) · Equity ${formatFixed(activeBot.equity, 2)} USDT`
              : 'In attesa dei primi dati di mercato...'}
          </p>
        </div>

        <div className="panel-actions">
          <label htmlFor="focus-bot-select" className="inline-label">
            Bot su grafico
          </label>
          <select
            id="focus-bot-select"
            value={selectedBotId ?? ''}
            onChange={(e) => onSelectBotId(e.target.value || null)}
          >
            <option value="">Top Leaderboard (Auto)</option>
            {selectableBots.map((bot) => (
              <option key={bot.bot_id} value={bot.bot_id}>
                {bot.bot_id} · {bot.breed} ({formatFixed(bot.equity, 1)}U)
              </option>
            ))}
          </select>
          {activeBot && (
            <button
              type="button"
              className="btn-chip"
              onClick={() => onInspectBotId(activeBot.bot_id)}
              title="Apri Bot Inspector (genoma, breakdown e trade)"
            >
              <Eye size={14} aria-hidden="true" />
              <span>Ispeziona</span>
            </button>
          )}
        </div>
      </div>

      <div ref={containerRef} className="chart-canvas" />
    </section>
  );
}
