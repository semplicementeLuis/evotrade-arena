import { Calendar, Flame, Infinity as InfinityIcon, Shield, Zap } from 'lucide-react';
import type { RoundStatus } from '../types/telemetry';
import { formatFixed, safeNum } from '../utils/format';

interface RoundBannerProps {
  roundStatus: RoundStatus | undefined;
  measuredSps?: number;
  busy: boolean;
  onCompleteTurbo: () => void;
}

function formatEta(seconds: number): string {
  const s = Math.max(0, safeNum(seconds, 0));
  if (s < 1) return '< 1s';
  if (s < 60) return `~${Math.round(s)}s`;
  if (s < 3600) {
    const mins = Math.floor(s / 60);
    const rem = Math.round(s % 60);
    return rem > 0 ? `~${mins}m ${rem}s` : `~${mins}m`;
  }
  const hrs = Math.floor(s / 3600);
  const mins = Math.round((s % 3600) / 60);
  return `~${hrs}h ${mins}m`;
}

export function RoundBanner({
  roundStatus,
  measuredSps,
  busy,
  onCompleteTurbo,
}: RoundBannerProps) {
  if (!roundStatus || !roundStatus.enabled) {
    return null;
  }

  const pct = Math.min(100, Math.max(0, safeNum(roundStatus.progress_pct, 0) * 100));
  const alive = roundStatus.alive_count ?? 0;
  const popSize = Math.max(1, roundStatus.population_size ?? 144);
  const eliminated = Math.max(0, roundStatus.eliminated_count ?? popSize - alive);
  const sps = safeNum(measuredSps, roundStatus.estimate?.steps_per_sec ?? 20);
  const effectiveLabel =
    Math.abs(roundStatus.effective_days - roundStatus.period_days) > 0.5
      ? `${formatFixed(roundStatus.effective_days, 1)}g (adattato ai dati reali)`
      : `${formatFixed(roundStatus.effective_days, 1)}g`;

  return (
    <section className="panel round-banner" aria-label="Stato Round Corrente">
      <div className="round-banner-top">
        <div className="round-banner-identity">
          <span className="round-badge">
            <Flame size={14} aria-hidden="true" />
            <span>ROUND #{roundStatus.round_number}</span>
          </span>
          {roundStatus.infinite_rounds && (
            <span className="round-mode-pill" title="Continua all'infinito finché non metti in pausa">
              <InfinityIcon size={13} aria-hidden="true" />
              <span>Infinito</span>
            </span>
          )}
          {roundStatus.turbo_round && (
            <span className="round-mode-pill round-mode-turbo">
              <Zap size={12} aria-hidden="true" />
              <span>Turbo</span>
            </span>
          )}
          <strong className="round-symbol">{roundStatus.symbol}</strong>
          <span className="round-tf-chip">{roundStatus.timeframe}</span>
          <span className="round-window-dates">
            <Calendar size={13} aria-hidden="true" />
            <span>
              {roundStatus.window_start || '—'} → {roundStatus.window_end || '—'} ({effectiveLabel})
            </span>
          </span>
        </div>

        <div className="round-banner-actions">
          <span className="round-alive-pill" title="Sopravvissuti Battle Royale in questo round">
            <Shield size={13} aria-hidden="true" />
            <span>
              Vivi: <strong>{alive}</strong>/{popSize}
              {eliminated > 0 ? ` (-${eliminated})` : ''}
            </span>
          </span>
          <button
            type="button"
            className="btn-action btn-turbo"
            disabled={busy}
            onClick={onCompleteTurbo}
            title="Completa subito le barre rimanenti di questo round alla massima velocità"
          >
            <Zap size={14} aria-hidden="true" />
            <span>{busy ? 'Elaborazione...' : 'Completa Round in Turbo'}</span>
          </button>
        </div>
      </div>

      <div className="round-progress-row">
        <div
          className="round-progress-track"
          role="progressbar"
          aria-valuenow={Math.round(pct)}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-label="Avanzamento round corrente"
        >
          <div className="round-progress-fill" style={{ width: `${pct}%` }} />
        </div>
        <div className="round-progress-meta mono-val">
          <span>
            {roundStatus.bars_done} / {roundStatus.bars_total} barre ({formatFixed(pct, 1)}%)
          </span>
          <span>ETA: {formatEta(roundStatus.eta_seconds)}</span>
          <span>{formatFixed(sps, 0)} barre/s</span>
        </div>
      </div>
    </section>
  );
}
