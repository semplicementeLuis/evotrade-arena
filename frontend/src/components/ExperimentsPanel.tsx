import { useCallback, useEffect, useState } from 'react';
import { FlaskConical, GitCompare, Save, Trash2 } from 'lucide-react';
import type { ExperimentCompareResponse, ExperimentRun } from '../types/telemetry';
import { formatFixed } from '../utils/format';

interface ExperimentsPanelProps {
  active: boolean;
}

export function ExperimentsPanel({ active }: ExperimentsPanelProps) {
  const [runs, setRuns] = useState<ExperimentRun[]>([]);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [comparison, setComparison] = useState<ExperimentCompareResponse | null>(null);
  const [runName, setRunName] = useState<string>('');
  const [notes, setNotes] = useState<string>('');
  const [busy, setBusy] = useState<boolean>(false);
  const [notice, setNotice] = useState<string | null>(null);

  const refreshRuns = useCallback(async () => {
    try {
      const resp = await fetch('/api/experiments?limit=50');
      if (resp.ok) {
        setRuns((await resp.json()) as ExperimentRun[]);
      }
    } catch {
      // ignore
    }
  }, []);

  useEffect(() => {
    if (active) {
      void refreshRuns();
    }
  }, [active, refreshRuns]);

  const handleSnapshot = async () => {
    setBusy(true);
    setNotice(null);
    try {
      const resp = await fetch('/api/experiments/snapshot', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name: runName.trim() || null,
          notes: notes.trim(),
          tags: ['dashboard'],
        }),
      });
      if (resp.ok) {
        setRunName('');
        setNotes('');
        setNotice('Snapshot esperimento salvato in SQLite.');
        await refreshRuns();
      }
    } finally {
      setBusy(false);
    }
  };

  const handleToggleSelect = (runId: string) => {
    setSelectedIds((prev) =>
      prev.includes(runId) ? prev.filter((id) => id !== runId) : [...prev.slice(-4), runId],
    );
  };

  const handleCompare = async () => {
    if (selectedIds.length < 2) return;
    setBusy(true);
    try {
      const resp = await fetch('/api/experiments/compare', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ run_ids: selectedIds }),
      });
      if (resp.ok) {
        setComparison((await resp.json()) as ExperimentCompareResponse);
      }
    } finally {
      setBusy(false);
    }
  };

  const handleDelete = async (runId: string) => {
    const resp = await fetch(`/api/experiments/${encodeURIComponent(runId)}`, { method: 'DELETE' });
    if (resp.ok) {
      setSelectedIds((prev) => prev.filter((id) => id !== runId));
      await refreshRuns();
    }
  };

  return (
    <div className="validation-grid">
      <div className="validation-header-bar">
        <div className="title-with-icon">
          <FlaskConical size={17} aria-hidden="true" />
          <div>
            <h3>Experiment Tracker &amp; Confronto Run (SQLite)</h3>
            <p className="panel-sub">
              Registra lo stato attuale dell&apos;arena e confronta A/B configurazioni, equity e DSR
              tra sessioni diverse
            </p>
          </div>
        </div>

        <div className="validation-actions">
          <button
            type="button"
            className="btn-chip"
            disabled={busy || selectedIds.length < 2}
            onClick={() => void handleCompare()}
          >
            <GitCompare size={14} aria-hidden="true" />
            <span>Confronta ({selectedIds.length})</span>
          </button>
        </div>
      </div>

      <div className="exp-snapshot-bar">
        <input
          type="text"
          className="checkpoint-input"
          placeholder="Nome esperimento (es. multi_asset_mut_alta)"
          value={runName}
          onChange={(e) => setRunName(e.target.value)}
        />
        <input
          type="text"
          className="checkpoint-input"
          placeholder="Note opzionali..."
          value={notes}
          onChange={(e) => setNotes(e.target.value)}
        />
        <button
          type="button"
          className="btn-action btn-primary"
          disabled={busy}
          onClick={() => void handleSnapshot()}
        >
          <Save size={14} aria-hidden="true" />
          <span>Salva Snapshot</span>
        </button>
      </div>

      {notice && (
        <p className="checkpoint-notice" role="status">
          {notice}
        </p>
      )}

      <div className="table-wrapper" tabIndex={0} role="region" aria-label="Storico esperimenti">
        <table className="arena-table">
          <thead>
            <tr>
              <th scope="col">Sel</th>
              <th scope="col">Nome</th>
              <th scope="col">Asset</th>
              <th scope="col">Step</th>
              <th scope="col">Maturi</th>
              <th scope="col">Mean Eq</th>
              <th scope="col">Max Eq</th>
              <th scope="col">Cryo</th>
              <th scope="col">Best DSR</th>
              <th scope="col">Azioni</th>
            </tr>
          </thead>
          <tbody>
            {runs.length === 0 ? (
              <tr>
                <td colSpan={10} className="empty-cell">
                  Nessun esperimento salvato ancora. Premi &ldquo;Salva Snapshot&rdquo; o avvia la
                  CLI con <code>--track-experiment</code>.
                </td>
              </tr>
            ) : (
              runs.map((r) => (
                <tr key={r.run_id}>
                  <th scope="row">
                    <input
                      type="checkbox"
                      aria-label={`Seleziona ${r.name}`}
                      checked={selectedIds.includes(r.run_id)}
                      onChange={() => handleToggleSelect(r.run_id)}
                    />
                  </th>
                  <td>
                    <strong>{r.name}</strong>
                    {r.notes && <div className="panel-sub">{r.notes}</div>}
                  </td>
                  <td className="mono-cell">{r.symbol}</td>
                  <td className="mono-cell">{r.steps_executed}</td>
                  <td className="mono-cell">{r.mature_count}</td>
                  <td className="mono-cell">{formatFixed(r.mean_equity, 2)}</td>
                  <td className="mono-cell val-positive">{formatFixed(r.max_equity, 2)}</td>
                  <td className="mono-cell">{r.cryobank_archived}</td>
                  <td className="mono-cell">{formatFixed(r.best_dsr, 3)}</td>
                  <td>
                    <button
                      type="button"
                      className="btn-chip"
                      aria-label={`Elimina ${r.name}`}
                      onClick={() => void handleDelete(r.run_id)}
                    >
                      <Trash2 size={12} aria-hidden="true" />
                    </button>
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>

      {comparison && comparison.runs.length >= 2 && (
        <div className="medium-card">
          <h4>Confronto Configurazioni Differenziate ({comparison.config_diffs.length} parametri)</h4>
          {comparison.config_diffs.length === 0 ? (
            <p className="panel-sub">I run selezionati condividono la stessa configurazione.</p>
          ) : (
            <div className="table-wrapper inspector-trades-wrap">
              <table className="arena-table">
                <thead>
                  <tr>
                    <th scope="col">Parametro Config</th>
                    {comparison.runs.map((r) => (
                      <th key={r.run_id} scope="col">
                        {r.name}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {comparison.config_diffs.slice(0, 25).map((diff) => (
                    <tr key={diff.param}>
                      <th scope="row" className="mono-cell">
                        {diff.param}
                      </th>
                      {comparison.runs.map((r) => (
                        <td key={r.run_id} className="mono-cell">
                          {JSON.stringify(diff.values[r.run_id])}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
