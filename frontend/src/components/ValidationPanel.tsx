import { CheckCircle2, Play, ShieldCheck, XCircle } from 'lucide-react';
import type { FinalistSummary, ValidationStatusResponse } from '../types/telemetry';
import { formatFixed } from '../utils/format';

interface ValidationPanelProps {
  validationStatus: ValidationStatusResponse;
  finalists: FinalistSummary[];
  onTriggerValidation: (opts?: { candidate_limit?: number; validation_bars?: number }) => void;
  onRefreshFinalists: () => void;
}

export function ValidationPanel({
  validationStatus,
  finalists,
  onTriggerValidation,
  onRefreshFinalists,
}: ValidationPanelProps) {
  const isRunning = validationStatus.status === 'running';
  const summary = validationStatus.summary;

  return (
    <div className="validation-grid">
      <div className="validation-header-bar">
        <div>
          <h3>Pipeline Validazione a 3 Stadi &amp; Esportazione Finalisti</h3>
          <p className="panel-sub">
            Walk-Forward OOS + Embargo 120m + Cross-Asset · Stationary Bootstrap · Stress 2x + DSR
          </p>
        </div>

        <div className="validation-actions">
          <button
            type="button"
            className="btn-action btn-primary"
            disabled={isRunning}
            onClick={() => onTriggerValidation({ candidate_limit: 6, validation_bars: 2400 })}
          >
            <Play size={15} aria-hidden="true" />
            <span>{isRunning ? 'Validazione in corso...' : 'Avvia Validazione & Export'}</span>
          </button>
          <button type="button" className="btn-chip" onClick={onRefreshFinalists}>
            Aggiorna Finalisti
          </button>
        </div>
      </div>

      <div className="validation-status-box">
        <span className="kpi-label">Stato Pipeline:</span>
        <strong className={`status-tag status-${validationStatus.status}`}>
          {validationStatus.status.toUpperCase()}
        </strong>
        {validationStatus.error && (
          <span className="val-negative">Errore: {validationStatus.error}</span>
        )}
        {summary && (
          <span className="mono-val">
            Valutati: {summary.candidates_evaluated} · Promossi: {summary.candidates_passed} ·
            Esportati: {summary.exported_count}
          </span>
        )}
      </div>

      {summary && summary.reports.length > 0 && (
        <div
          tabIndex={0}
          role="region"
          aria-labelledby="validation-reports-heading"
          className="table-wrapper"
        >
          <table className="arena-table validation-table">
            <caption id="validation-reports-heading" className="sr-only">
              Risultati ultima validazione a 3 stadi
            </caption>
            <thead>
              <tr>
                <th scope="col">Bot ID</th>
                <th scope="col">Razza</th>
                <th scope="col">Esito</th>
                <th scope="col">DSR</th>
                <th scope="col">Verifiche Fallite</th>
              </tr>
            </thead>
            <tbody>
              {summary.reports.map((rep) => (
                <tr key={rep.bot_id}>
                  <th scope="row" className="mono-cell">
                    {rep.bot_id}
                  </th>
                  <td>{rep.breed}</td>
                  <td>
                    {rep.passed ? (
                      <span className="pill-sm pill-mature">
                        <CheckCircle2 size={13} aria-hidden="true" /> PASS
                      </span>
                    ) : (
                      <span className="pill-sm side-short">
                        <XCircle size={13} aria-hidden="true" /> FAIL
                      </span>
                    )}
                  </td>
                  <td className="mono-cell">{formatFixed(rep.dsr, 4)}</td>
                  <td>{rep.failed_checks.length ? rep.failed_checks.join(', ') : '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <div>
        <div className="title-with-icon" style={{ marginBottom: '0.5rem' }}>
          <ShieldCheck size={16} aria-hidden="true" />
          <h4>Bundle Finalisti Esportati ({finalists.length})</h4>
        </div>

        <div
          tabIndex={0}
          role="region"
          aria-label="Lista finalisti esportati"
          className="table-wrapper"
        >
          <table className="arena-table finalists-table">
            <thead>
              <tr>
                <th scope="col">Bot ID</th>
                <th scope="col">Razza</th>
                <th scope="col">Simbolo</th>
                <th scope="col">DSR</th>
                <th scope="col">Schema Hash</th>
                <th scope="col">Directory Bundle</th>
              </tr>
            </thead>
            <tbody>
              {finalists.length === 0 ? (
                <tr>
                  <td colSpan={6} className="empty-cell">
                    Nessun finalista esportato in exports/finalists/. Avvia la validazione sopra.
                  </td>
                </tr>
              ) : (
                finalists.map((f) => (
                  <tr key={f.bot_id}>
                    <th scope="row" className="mono-cell">
                      {f.bot_id}
                    </th>
                    <td>{f.breed}</td>
                    <td>{f.symbol}</td>
                    <td className="mono-cell">{formatFixed(f.dsr, 4)}</td>
                    <td className="mono-cell">{f.feature_schema_hash.slice(0, 12)}…</td>
                    <td className="mono-cell">{f.bundle_dir}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
