import { useEffect, useMemo, useRef, useState } from 'react';
import {
  ColorType,
  LineSeries,
  createChart,
  type IChartApi,
  type ISeriesApi,
  type LineData,
  type UTCTimestamp,
} from 'lightweight-charts';
import type { EquityCurvePoint } from '../types/telemetry';

interface EquityCurvesPanelProps {
  curves: EquityCurvePoint[];
}

const BREED_SERIES_META: Array<{ key: string; label: string; color: string }> = [
  { key: 'linear_logistic', label: 'Linear/Logistic', color: '#38bdf8' },
  { key: 'gp_tree', label: 'GP Tree', color: '#a78bfa' },
  { key: 'neural_neat', label: 'Neural NEAT', color: '#22c55e' },
  { key: 'mixture_of_experts', label: 'Mixture of Experts', color: '#f59e0b' },
  { key: 'rule_specialist', label: 'Rule Specialist', color: '#fb7185' },
  { key: 'hybrid_ensemble', label: 'Hybrid Ensemble', color: '#2dd4bf' },
];

export function EquityCurvesPanel({ curves }: EquityCurvesPanelProps) {
  const [metric, setMetric] = useState<'mean_equity' | 'best_equity'>('mean_equity');
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const seriesMapRef = useRef<Record<string, ISeriesApi<'Line'>>>({});

  const normalizedCurves = useMemo(() => {
    const bySec = new Map<number, EquityCurvePoint>();
    for (const pt of curves) {
      if (pt.ts_ms > 0) {
        bySec.set(Math.floor(pt.ts_ms / 1000), pt);
      }
    }
    return Array.from(bySec.entries())
      .sort((a, b) => a[0] - b[0])
      .map(([sec, pt]) => ({ sec: sec as UTCTimestamp, pt }));
  }, [curves]);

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
      rightPriceScale: { borderColor: 'rgba(148, 163, 184, 0.25)' },
      timeScale: {
        borderColor: 'rgba(148, 163, 184, 0.25)',
        timeVisible: true,
        secondsVisible: false,
        fixLeftEdge: true,
        fixRightEdge: true,
        rightOffset: 0,
      },
      width: el.clientWidth || 640,
      height: el.clientHeight || 280,
    });

    const created: Record<string, ISeriesApi<'Line'>> = {};
    for (const meta of BREED_SERIES_META) {
      created[meta.key] = chart.addSeries(LineSeries, {
        color: meta.color,
        lineWidth: 2,
        title: meta.label,
      });
    }

    chartRef.current = chart;
    seriesMapRef.current = created;

    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const { width, height } = entry.contentRect;
        if (width > 0 && height > 0) {
          chart.applyOptions({ width: Math.floor(width), height: Math.floor(height) });
          chart.timeScale().fitContent();
        }
      }
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
      chart.remove();
      chartRef.current = null;
      seriesMapRef.current = {};
    };
  }, []);

  useEffect(() => {
    const map = seriesMapRef.current;
    for (const meta of BREED_SERIES_META) {
      const series = map[meta.key];
      if (!series) continue;
      const lineData: LineData<UTCTimestamp>[] = [];
      for (const item of normalizedCurves) {
        const val = item.pt[metric]?.[meta.key];
        if (typeof val === 'number' && Number.isFinite(val)) {
          lineData.push({ time: item.sec, value: val });
        }
      }
      series.setData(lineData);
    }
    chartRef.current?.timeScale().fitContent();
  }, [metric, normalizedCurves]);

  return (
    <section className="panel chart-panel" aria-label="Curve equity comparative per razza">
      <div className="panel-header">
        <div>
          <h2>Curve Equity Comparative (6 Razze)</h2>
          <p className="panel-sub">Confronto continuo in USDT tra le 6 razze evolutive</p>
        </div>
        <div className="segmented-toggle" role="group" aria-label="Metrica curve equity">
          <button
            type="button"
            className={metric === 'mean_equity' ? 'is-active' : ''}
            onClick={() => setMetric('mean_equity')}
          >
            Media Razza
          </button>
          <button
            type="button"
            className={metric === 'best_equity' ? 'is-active' : ''}
            onClick={() => setMetric('best_equity')}
          >
            Migliore Razza
          </button>
        </div>
      </div>

      <div className="legend-row" aria-label="Legenda razze">
        {BREED_SERIES_META.map((meta) => (
          <span key={meta.key} className="legend-item">
            <span className="legend-swatch" style={{ backgroundColor: meta.color }} />
            <span>{meta.label}</span>
          </span>
        ))}
      </div>

      <div ref={containerRef} className="chart-canvas chart-canvas-sm" />
    </section>
  );
}
