import { useRef, useState, type KeyboardEvent } from 'react';
import type {
  CryobankSummary,
  FinalistSummary,
  GenealogyEvent,
  MetaPortfolioManifest,
  RoundStatus,
  ValidationStatusResponse,
  VitalStats,
} from '../types/telemetry';
import { formatFixed, safeNum } from '../utils/format';
import { ExperimentsPanel } from './ExperimentsPanel';
import { PaperTradingPanel } from './PaperTradingPanel';
import { RoundsHistoryPanel } from './RoundsHistoryPanel';
import { ValidationPanel } from './ValidationPanel';

interface EcologyTabsProps {
  indicatorUsage: Record<string, number>;
  vitalStats: VitalStats | undefined;
  genealogy: GenealogyEvent[];
  cryobank: CryobankSummary | undefined;
  roundStatus: RoundStatus | undefined;
  validationStatus: ValidationStatusResponse;
  finalists: FinalistSummary[];
  metaPortfolio: MetaPortfolioManifest | null;
  onTriggerValidation: (opts?: { candidate_limit?: number; validation_bars?: number }) => void;
  onRefreshFinalists: () => void;
  onBuildMetaPortfolio: (weighting: 'risk_parity' | 'dsr' | 'equal') => void;
}

type TabId =
  | 'indicators'
  | 'rounds'
  | 'genealogy'
  | 'cryobank'
  | 'validation'
  | 'paper'
  | 'experiments';

const TABS: Array<{ id: TabId; label: string }> = [
  { id: 'indicators', label: 'Indicatori & Mortalità' },
  { id: 'rounds', label: 'Round & Carriera' },
  { id: 'genealogy', label: 'Genealogia & Eventi' },
  { id: 'cryobank', label: 'Cryobank Multi-Regime' },
  { id: 'validation', label: 'Validazione & Finalisti' },
  { id: 'paper', label: 'Paper Trading & Alert' },
  { id: 'experiments', label: 'Esperimenti & Run' },
];

export function EcologyTabs({
  indicatorUsage,
  vitalStats,
  genealogy,
  cryobank,
  roundStatus,
  validationStatus,
  finalists,
  metaPortfolio,
  onTriggerValidation,
  onRefreshFinalists,
  onBuildMetaPortfolio,
}: EcologyTabsProps) {
  const [activeTab, setActiveTab] = useState<TabId>('indicators');
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([]);

  const handleKeyDown = (idx: number, e: KeyboardEvent<HTMLButtonElement>) => {
    let nextIdx = idx;
    if (e.key === 'ArrowRight') nextIdx = (idx + 1) % TABS.length;
    else if (e.key === 'ArrowLeft') nextIdx = (idx - 1 + TABS.length) % TABS.length;
    else if (e.key === 'Home') nextIdx = 0;
    else if (e.key === 'End') nextIdx = TABS.length - 1;
    else return;

    e.preventDefault();
    const nextTab = TABS[nextIdx];
    setActiveTab(nextTab.id);
    const btn = tabRefs.current[nextIdx];
    btn?.focus();
    btn?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  };

  const sortedIndicators = Object.entries(indicatorUsage)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 14);
  const maxIndicatorCount = Math.max(1, ...sortedIndicators.map(([, c]) => c));
  const deathReasons = Object.entries(vitalStats?.death_counts_by_reason ?? {});

  return (
    <section className="panel ecology-panel" aria-label="Analisi ecologia evolutiva e validazione">
      <div className="tabs">
        <div role="tablist" aria-label="Sezioni ecologia e validazione" className="tablist">
          {TABS.map((tab, idx) => (
            <button
              key={tab.id}
              ref={(el) => {
                tabRefs.current[idx] = el;
              }}
              type="button"
              role="tab"
              id={`tab-${tab.id}`}
              aria-selected={activeTab === tab.id}
              tabIndex={activeTab === tab.id ? 0 : -1}
              onClick={() => setActiveTab(tab.id)}
              onKeyDown={(e) => handleKeyDown(idx, e)}
            >
              {tab.label}
            </button>
          ))}
        </div>

        <div
          role="tabpanel"
          id="panel-indicators"
          aria-labelledby="tab-indicators"
          hidden={activeTab !== 'indicators'}
        >
          <div className="tabpanel-body indicators-grid">
            <div>
              <h3>Distribuzione Indicatori Più Usati</h3>
              {sortedIndicators.length === 0 ? (
                <p className="panel-sub">Nessun dato sugli indicatori disponibile.</p>
              ) : (
                <ul className="bar-list">
                  {sortedIndicators.map(([name, count]) => (
                    <li key={name} className="bar-item">
                      <div className="bar-label-row">
                        <span className="mono-cell">{name}</span>
                        <span className="mono-val">{count}</span>
                      </div>
                      <div className="bar-track">
                        <div
                          className="bar-fill"
                          style={{ width: `${Math.min(100, (count / maxIndicatorCount) * 100)}%` }}
                        />
                      </div>
                    </li>
                  ))}
                </ul>
              )}
            </div>

            <div>
              <h3>Cause di Mortalità Ecologica</h3>
              {deathReasons.length === 0 ? (
                <p className="panel-sub">Nessun decesso registrato finora.</p>
              ) : (
                <ul className="reason-list">
                  {deathReasons.map(([reason, count]) => (
                    <li key={reason} className="reason-row">
                      <span>{reason}</span>
                      <strong className="mono-val">{count}</strong>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </div>
        </div>

        <div
          role="tabpanel"
          id="panel-rounds"
          aria-labelledby="tab-rounds"
          hidden={activeTab !== 'rounds'}
        >
          <div className="tabpanel-body">
            <RoundsHistoryPanel roundStatus={roundStatus} />
          </div>
        </div>

        <div
          role="tabpanel"
          id="panel-genealogy"
          aria-labelledby="tab-genealogy"
          hidden={activeTab !== 'genealogy'}
        >
          <div className="tabpanel-body">
            <h3>Registro Genealogico &amp; Eventi Vitali</h3>
            <div
              tabIndex={0}
              role="region"
              aria-label="Eventi genealogici recenti"
              className="table-wrapper"
            >
              <table className="arena-table genealogy-table">
                <thead>
                  <tr>
                    <th scope="col">Step</th>
                    <th scope="col">Evento</th>
                    <th scope="col">Bot ID</th>
                    <th scope="col">Razza</th>
                    <th scope="col">Gen</th>
                    <th scope="col">Genitori</th>
                    <th scope="col">Motivo</th>
                    <th scope="col">Equity</th>
                    <th scope="col">Fitness</th>
                  </tr>
                </thead>
                <tbody>
                  {genealogy.length === 0 ? (
                    <tr>
                      <td colSpan={9} className="empty-cell">
                        Nessun evento vitale registrato ancora (nascite/decessi appariranno durante
                        la simulazione).
                      </td>
                    </tr>
                  ) : (
                    genealogy
                      .slice()
                      .reverse()
                      .map((ev, i) => (
                        <tr key={`${ev.step_idx}-${ev.bot_id}-${i}`}>
                          <th scope="row" className="mono-cell">
                            {ev.step_idx}
                          </th>
                          <td>{ev.event_type}</td>
                          <td className="mono-cell">{ev.bot_id}</td>
                          <td>{ev.breed}</td>
                          <td className="mono-cell">{ev.generation}</td>
                          <td className="mono-cell">
                            {ev.parent_ids.length ? ev.parent_ids.join(', ') : '—'}
                          </td>
                          <td>{ev.reason || '—'}</td>
                          <td className="mono-cell">{formatFixed(ev.final_equity, 2)}</td>
                          <td className="mono-cell">{formatFixed(ev.fitness, 4)}</td>
                        </tr>
                      ))
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </div>

        <div
          role="tabpanel"
          id="panel-cryobank"
          aria-labelledby="tab-cryobank"
          hidden={activeTab !== 'cryobank'}
        >
          <div className="tabpanel-body">
            <div className="cryobank-meta">
              <span>
                Totale archiviati: <strong>{cryobank?.total_archived ?? 0}</strong>
              </span>
              <span>
                Capacità/regime: <strong>{cryobank?.capacity_per_regime ?? 24}</strong>
              </span>
              <span>
                Re-iniezione: <strong>{formatFixed(safeNum(cryobank?.reinjection_pct, 0.12) * 100, 0)}%</strong>
              </span>
              <span>
                Re-iniezioni totali: <strong>{cryobank?.reinjections_total ?? 0}</strong>
              </span>
              <span>
                Ultimo evento: <strong>{cryobank?.last_reinjection_reason ?? 'Nessuno'}</strong>
              </span>
            </div>

            <div className="cryo-grid">
              {Object.entries(cryobank?.counts_by_regime ?? {}).map(([regime, count]) => {
                const topList = cryobank?.top_by_regime?.[regime] ?? [];
                return (
                  <article key={regime} className="cryo-card">
                    <div className="cryo-card-head">
                      <h4>{regime}</h4>
                      <span className="pill-sm pill-mature">{count} elite</span>
                    </div>
                    {topList.length === 0 ? (
                      <p className="panel-sub">Nessun bot maturo archiviato in questo regime.</p>
                    ) : (
                      <ul className="cryo-top-list">
                        {topList.slice(0, 5).map((entry) => (
                          <li key={entry.bot_id} className="cryo-entry">
                            <span className="mono-cell">{entry.bot_id}</span>
                            <span>{entry.breed}</span>
                            <span className="mono-val">fit {formatFixed(entry.fitness, 3)}</span>
                          </li>
                        ))}
                      </ul>
                    )}
                  </article>
                );
              })}
            </div>
          </div>
        </div>

        <div
          role="tabpanel"
          id="panel-validation"
          aria-labelledby="tab-validation"
          hidden={activeTab !== 'validation'}
        >
          <div className="tabpanel-body">
            <ValidationPanel
              validationStatus={validationStatus}
              finalists={finalists}
              metaPortfolio={metaPortfolio}
              onTriggerValidation={onTriggerValidation}
              onRefreshFinalists={onRefreshFinalists}
              onBuildMetaPortfolio={onBuildMetaPortfolio}
            />
          </div>
        </div>

        <div
          role="tabpanel"
          id="panel-paper"
          aria-labelledby="tab-paper"
          hidden={activeTab !== 'paper'}
        >
          <div className="tabpanel-body">
            <PaperTradingPanel
              finalists={finalists}
              metaPortfolio={metaPortfolio}
              active={activeTab === 'paper'}
            />
          </div>
        </div>

        <div
          role="tabpanel"
          id="panel-experiments"
          aria-labelledby="tab-experiments"
          hidden={activeTab !== 'experiments'}
        >
          <div className="tabpanel-body">
            <ExperimentsPanel active={activeTab === 'experiments'} />
          </div>
        </div>
      </div>
    </section>
  );
}
