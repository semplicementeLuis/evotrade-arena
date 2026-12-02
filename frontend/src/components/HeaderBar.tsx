import { Activity, Pause, Play, Radio } from 'lucide-react';
import type { WsStatus } from '../hooks/useArenaStream';
import type { ArenaTelemetry, HealthResponse } from '../types/telemetry';
import { formatFixed, safeNum } from '../utils/format';

interface HeaderBarProps {
  telemetry: ArenaTelemetry | null;
  health: HealthResponse | null;
  wsStatus: WsStatus;
  onTogglePause: (nextPaused: boolean) => void;
}

const REGIME_LABELS: Record<string, { label: string; tone: string }> = {
  bull_trend: { label: 'Bull Trend', tone: 'badge-bull' },
  bear_trend: { label: 'Bear Trend', tone: 'badge-bear' },
  sideways: { label: 'Sideways', tone: 'badge-sideways' },
  high_vol_crash: { label: 'High-Vol Crash', tone: 'badge-crash' },
};

export function HeaderBar({ telemetry, health, wsStatus, onTogglePause }: HeaderBarProps) {
  const symbol = telemetry?.symbol ?? health?.symbol ?? 'BTC/USDT';
  const curriculum = telemetry?.curriculum_symbols ?? health?.curriculum_symbols ?? [];
  const assetSwitches = safeNum(
    telemetry?.asset_switches_total ?? health?.asset_switches_total,
    0,
  );
  const regime = telemetry?.regime ?? 'sideways';
  const regimeMeta = REGIME_LABELS[regime] ?? { label: regime, tone: 'badge-sideways' };
  const stepIdx = safeNum(telemetry?.step_idx ?? health?.step_idx, 0);
  const paused = telemetry?.controls?.paused ?? health?.paused ?? false;
  const speed = safeNum(telemetry?.controls?.speed_multiplier ?? health?.speed_multiplier, 1.0);
  const dataMode = telemetry?.data_mode ?? health?.data_mode ?? 'hybrid';
  const wsHz = safeNum(health?.ws_hz, 12);

  return (
    <header className="arena-header">
      <div className="header-brand">
        <span className="brand-mark" aria-hidden="true">
          <Activity size={20} />
        </span>
        <div>
          <h1 className="brand-title">EvoTrade Arena</h1>
          <p className="brand-subtitle">
            Neuroevoluzione &amp; Ecosistema Perpetuo USDT-M (1m–5m)
          </p>
        </div>
      </div>

      <div className="header-meta">
        <span className="pill pill-symbol">{symbol}</span>
        {curriculum.length > 1 && (
          <span
            className="pill pill-curriculum"
            title={`Curriculum multi-asset attivo (${curriculum.join(' → ')}) · ${assetSwitches} rotazioni`}
          >
            Multi-Asset ({curriculum.length}) · {assetSwitches} switch
          </span>
        )}
        <span className={`pill ${regimeMeta.tone}`}>{regimeMeta.label}</span>
        <span className="pill pill-neutral">Feed: {dataMode}</span>
        <span className="pill pill-mono">Step #{stepIdx.toLocaleString()}</span>
        <span className="pill pill-mono">{formatFixed(speed, 2, 1)}x</span>
        <span
          className={`pill ws-pill ws-${wsStatus}`}
          role="status"
          aria-live="polite"
        >
          <Radio size={14} aria-hidden="true" />
          <span>
            WS {wsStatus.toUpperCase()} ({formatFixed(wsHz, 0, 12)} Hz)
          </span>
        </span>
        <button
          type="button"
          className={`btn-toggle-pause ${paused ? 'is-paused' : 'is-running'}`}
          onClick={() => onTogglePause(!paused)}
        >
          {paused ? <Play size={15} aria-hidden="true" /> : <Pause size={15} aria-hidden="true" />}
          <span>{paused ? 'Riprendi' : 'Pausa'}</span>
        </button>
      </div>
    </header>
  );
}
