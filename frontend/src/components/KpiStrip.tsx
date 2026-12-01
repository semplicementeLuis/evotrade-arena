import type { ArenaTelemetry } from '../types/telemetry';
import { formatFixed, safeNum } from '../utils/format';

interface KpiStripProps {
  telemetry: ArenaTelemetry | null;
}

export function KpiStrip({ telemetry }: KpiStripProps) {
  const popSize = safeNum(telemetry?.population_size, 144);
  const vitals = telemetry?.vital_stats;
  const matureCount = safeNum(vitals?.mature_count, 0);
  const meanEq = safeNum(vitals?.mean_equity, 100.0);
  const maxEq = safeNum(vitals?.max_equity, 100.0);
  const birthRate = safeNum(vitals?.birth_rate ?? telemetry?.birth_rate, 0) * 100;
  const mortRate = safeNum(vitals?.mortality_rate ?? telemetry?.mortality_rate, 0) * 100;
  const cryoTotal = safeNum(telemetry?.cryobank?.total_archived, 0);
  const birthsTotal = safeNum(telemetry?.births_total, 0);
  const deathsTotal = safeNum(telemetry?.deaths_total, 0);

  return (
    <section className="kpi-strip" aria-label="Metriche principali dell'arena">
      <article className="kpi-card">
        <span className="kpi-label">Popolazione / Maturi</span>
        <strong className="kpi-value">
          {popSize} <span className="kpi-sub">({matureCount} maturi)</span>
        </strong>
      </article>

      <article className="kpi-card">
        <span className="kpi-label">Equity Media</span>
        <strong className="kpi-value">{formatFixed(meanEq, 2, 100)} USDT</strong>
      </article>

      <article className="kpi-card">
        <span className="kpi-label">Equity Massima</span>
        <strong className="kpi-value kpi-positive">{formatFixed(maxEq, 2, 100)} USDT</strong>
      </article>

      <article className="kpi-card">
        <span className="kpi-label">Tasso Natalità</span>
        <strong className="kpi-value">
          {formatFixed(birthRate, 1)}% <span className="kpi-sub">({birthsTotal} tot)</span>
        </strong>
      </article>

      <article className="kpi-card">
        <span className="kpi-label">Tasso Mortalità</span>
        <strong className="kpi-value kpi-warn">
          {formatFixed(mortRate, 1)}% <span className="kpi-sub">({deathsTotal} tot)</span>
        </strong>
      </article>

      <article className="kpi-card">
        <span className="kpi-label">Cryobank Archiviati</span>
        <strong className="kpi-value">{cryobankLabel(cryoTotal, telemetry?.cryobank?.reinjections_total ?? 0)}</strong>
      </article>
    </section>
  );
}

function cryoLabelNumber(v: number): string {
  return Number.isFinite(v) ? String(v) : '0';
}

function cryobankLabel(total: number, reinj: number): string {
  return `${cryoLabelNumber(total)} (${cryoLabelNumber(reinj)} reinj)`;
}
