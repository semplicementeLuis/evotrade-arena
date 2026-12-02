import { useEffect, useId, useRef } from 'react';
import { Activity, Cpu, RefreshCw, ShieldCheck, X } from 'lucide-react';
import type { BotDetailResponse } from '../types/telemetry';
import { formatFixed, formatPct, safeNum } from '../utils/format';

interface BotInspectorDialogProps {
  botId: string | null;
  detail: BotDetailResponse | null;
  loading: boolean;
  onClose: () => void;
  onRefresh: () => void;
  onFocusOnChart: (botId: string) => void;
  onValidateBot: (botId: string) => void;
}

function sideText(side: number): { label: string; cls: string } {
  if (side > 0) return { label: 'LONG', cls: 'side-long' };
  if (side < 0) return { label: 'SHORT', cls: 'side-short' };
  return { label: 'FLAT', cls: 'side-flat' };
}

function EquitySparkline({ values }: { values: number[] }) {
  if (values.length < 2) {
    return <p className="panel-sub">Storico equity individuale ancora in formazione.</p>;
  }
  const width = 520;
  const height = 100;
  const pad = 8;
  const minVal = Math.min(...values);
  const maxVal = Math.max(...values);
  const span = Math.max(1e-6, maxVal - minVal);
  const points = values
    .map((v, i) => {
      const x = pad + (i / Math.max(1, values.length - 1)) * (width - pad * 2);
      const y = height - pad - ((v - minVal) / span) * (height - pad * 2);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');
  const isPositive = values[values.length - 1] >= values[0];
  const stroke = isPositive ? '#22c55e' : '#ef4444';

  return (
    <div className="inspector-sparkline-wrap">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="inspector-sparkline"
        role="img"
        aria-label={`Curva equity individuale da ${formatFixed(minVal, 2)} a ${formatFixed(maxVal, 2)} USDT`}
      >
        <polyline fill="none" stroke={stroke} strokeWidth="2.2" points={points} />
      </svg>
      <div className="sparkline-meta">
        <span>Min: {formatFixed(minVal, 2)} USDT</span>
        <span>Ultimo: {formatFixed(values[values.length - 1], 2)} USDT</span>
        <span>Max: {formatFixed(maxVal, 2)} USDT</span>
      </div>
    </div>
  );
}

export function BotInspectorDialog({
  botId,
  detail,
  loading,
  onClose,
  onRefresh,
  onFocusOnChart,
  onValidateBot,
}: BotInspectorDialogProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const titleId = useId();

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (botId) {
      if (!dialog.open) {
        dialog.showModal();
      }
    } else if (dialog.open) {
      dialog.close();
    }
  }, [botId]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    const handleClose = () => {
      dialog.returnValue = '';
      onClose();
    };
    dialog.addEventListener('close', handleClose);

    // Fallback for browsers without native <dialog closedby="any"> light-dismiss
    let cleanupFallback: (() => void) | null = null;
    if (!('closedBy' in HTMLDialogElement.prototype)) {
      let pressedOutside = false;
      const isOutside = (e: PointerEvent) => {
        const r = dialog.getBoundingClientRect();
        return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
      };
      const onPointerDown = (e: PointerEvent) => {
        pressedOutside = isOutside(e);
      };
      const onPointerUp = (e: PointerEvent) => {
        if (pressedOutside && isOutside(e)) {
          dialog.close();
        }
        pressedOutside = false;
      };
      dialog.addEventListener('pointerdown', onPointerDown);
      dialog.addEventListener('pointerup', onPointerUp);
      cleanupFallback = () => {
        dialog.removeEventListener('pointerdown', onPointerDown);
        dialog.removeEventListener('pointerup', onPointerUp);
      };
    }

    return () => {
      dialog.removeEventListener('close', handleClose);
      cleanupFallback?.();
    };
  }, [onClose]);

  const side = sideText(detail?.account.position_side ?? 0);
  const fb = detail?.fitness_breakdown;
  const ts = detail?.trade_stats;
  const expl = detail?.explanation;

  return (
    <dialog
      ref={dialogRef}
      className="inspector-dialog"
      aria-labelledby={titleId}
      {...({ closedby: 'any' } as Record<string, string>)}
    >
      <div className="inspector-shell">
        <header className="inspector-header">
          <div className="inspector-title-group">
            <Cpu size={20} className="inspector-icon" aria-hidden="true" />
            <div>
              <h1 id={titleId} className="inspector-title">
                Bot Inspector · <span className="mono-val">{botId ?? '—'}</span>
              </h1>
              {detail && (
                <p className="panel-sub">
                  Razza <strong>{detail.breed}</strong> · Gen {detail.generation} · Età{' '}
                  {detail.age_candles}m · Hash{' '}
                  <span className="mono-cell">{detail.genome_hash.slice(0, 12)}</span>
                </p>
              )}
            </div>
          </div>

          <div className="inspector-header-actions">
            <button
              type="button"
              className="btn-chip"
              onClick={onRefresh}
              disabled={loading || !botId}
              aria-label="Aggiorna dati bot"
            >
              <RefreshCw size={14} aria-hidden="true" />
              <span>Aggiorna</span>
            </button>
            <form method="dialog">
              <button type="submit" className="btn-icon-close" aria-label="Chiudi Bot Inspector" autoFocus>
                <X size={18} aria-hidden="true" />
              </button>
            </form>
          </div>
        </header>

        <div className="inspector-body">
          {loading && !detail ? (
            <p className="panel-sub">Caricamento telemetria e genoma del bot...</p>
          ) : !detail ? (
            <p className="panel-sub">
              Il bot selezionato non è più presente nella popolazione attiva (potrebbe essere stato
              sostituito dall&apos;evoluzione).
            </p>
          ) : (
            <>
              <section className="inspector-section" aria-label="Stato conto e posizione">
                <div className="inspector-stat-grid">
                  <div className="inspector-stat">
                    <span className="kpi-label">Equity</span>
                    <strong
                      className={`mono-val ${safeNum(detail.account.equity) >= 100 ? 'val-positive' : 'val-negative'}`}
                    >
                      {formatFixed(detail.account.equity, 2)} USDT
                    </strong>
                  </div>
                  <div className="inspector-stat">
                    <span className="kpi-label">Posizione</span>
                    <span className={`pill-sm ${side.cls}`}>{side.label}</span>
                  </div>
                  <div className="inspector-stat">
                    <span className="kpi-label">PnL Non Realizzato</span>
                    <strong
                      className={`mono-val ${safeNum(detail.account.unrealized_pnl) >= 0 ? 'val-positive' : 'val-negative'}`}
                    >
                      {formatFixed(detail.account.unrealized_pnl, 3)} USDT
                    </strong>
                  </div>
                  <div className="inspector-stat">
                    <span className="kpi-label">Win Rate (Finestra)</span>
                    <strong className="mono-val">{formatPct(ts?.win_rate, 1)}</strong>
                  </div>
                  <div className="inspector-stat">
                    <span className="kpi-label">Trade Chiusi</span>
                    <strong className="mono-val">{detail.account.closed_trades}</strong>
                  </div>
                  <div className="inspector-stat">
                    <span className="kpi-label">Stato Maturità</span>
                    <span className={`pill-sm ${detail.mature ? 'pill-mature' : 'pill-newborn'}`}>
                      {detail.mature ? 'Maturo' : 'Giovane'}
                    </span>
                  </div>
                </div>

                {detail.account.position_side !== 0 && (
                  <div className="position-bar">
                    <span>Entry: {formatFixed(detail.account.entry_price, 2)}</span>
                    <span>Qty: {formatFixed(detail.account.position_qty, 5)}</span>
                    <span>SL: {detail.account.sl_price ? formatFixed(detail.account.sl_price, 2) : '—'}</span>
                    <span>TP: {detail.account.tp_price ? formatFixed(detail.account.tp_price, 2) : '—'}</span>
                    <span>Liq: {detail.account.liq_price ? formatFixed(detail.account.liq_price, 2) : '—'}</span>
                    <span>Hold: {detail.account.hold_candles}m</span>
                  </div>
                )}
              </section>

              <section className="inspector-section" aria-label="Curva equity individuale">
                <h2>Curva Equity Individuale</h2>
                <EquitySparkline values={detail.equity_history} />
              </section>

              {fb && (
                <section className="inspector-section" aria-label="Scomposizione fitness">
                  <h2>Breakdown Fitness Anti-Gambling</h2>
                  <div className="breakdown-grid">
                    <div className="breakdown-item">
                      <span>Score Finale</span>
                      <strong className="mono-val">{formatFixed(fb.score, 4)}</strong>
                    </div>
                    <div className="breakdown-item">
                      <span>Sortino</span>
                      <strong className="mono-val">{formatFixed(fb.sortino, 3)}</strong>
                    </div>
                    <div className="breakdown-item">
                      <span>Calmar</span>
                      <strong className="mono-val">{formatFixed(fb.calmar, 3)}</strong>
                    </div>
                    <div className="breakdown-item">
                      <span>Profit Factor</span>
                      <strong className="mono-val">{formatFixed(fb.profit_factor, 2)}</strong>
                    </div>
                    <div className="breakdown-item">
                      <span>Max Drawdown</span>
                      <strong className="mono-val val-negative">{formatPct(fb.max_drawdown, 2)}</strong>
                    </div>
                    <div className="breakdown-item">
                      <span>LCB Factor</span>
                      <strong className="mono-val">{formatFixed(fb.lcb_factor, 3)}</strong>
                    </div>
                    <div className="breakdown-item">
                      <span>Shrinkage</span>
                      <strong className="mono-val">{formatFixed(fb.shrinkage, 3)}</strong>
                    </div>
                    <div className="breakdown-item">
                      <span>Bloat Penalty</span>
                      <strong className="mono-val">{formatFixed(fb.bloat_penalty, 4)}</strong>
                    </div>
                  </div>
                </section>
              )}

              {expl && (
                <section className="inspector-section" aria-label="Explainability del genoma">
                  <h2>Explainability &amp; Logica del Genoma</h2>
                  <p className="expl-summary">{expl.summary}</p>
                  <div className="timing-row">
                    <span className="pill pill-mono">Min Hold: {expl.timing.min_hold_candles}m</span>
                    <span className="pill pill-mono">Max Hold: {expl.timing.max_hold_candles}m</span>
                    <span className="pill pill-mono">Cooldown: {expl.timing.cooldown_candles}m</span>
                    {detail.parent_ids.length > 0 && (
                      <span className="pill pill-mono">
                        Genitori: {detail.parent_ids.join(', ')}
                      </span>
                    )}
                  </div>

                  {expl.expressions.length > 0 && (
                    <div className="formula-list">
                      {expl.expressions.map((ex, i) => (
                        <div key={`${ex.label}-${i}`} className="formula-card">
                          <span className="formula-label">{ex.label}</span>
                          <code className="formula-code">{ex.formula}</code>
                        </div>
                      ))}
                    </div>
                  )}

                  {expl.top_features.length > 0 && (
                    <div className="top-features-block">
                      <h3>Indicatori Chiave Utilizzati</h3>
                      <div className="feature-chip-grid">
                        {expl.top_features.map((feat, i) => (
                          <div key={`${feat.name}-${feat.lag}-${i}`} className="feature-chip">
                            <span className="mono-cell">
                              {feat.name}
                              {feat.lag > 0 ? `[t-${feat.lag}]` : ''}
                            </span>
                            <span className="feature-role">
                              {feat.role} ({formatFixed(feat.weight, 2)})
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </section>
              )}

              <section className="inspector-section" aria-label="Storico trade dedicati">
                <h2>Ultimi Trade del Bot ({detail.recent_trades.length})</h2>
                {detail.recent_trades.length === 0 ? (
                  <p className="panel-sub">Nessun trade registrato finora per questo bot.</p>
                ) : (
                  <div className="table-wrapper inspector-trades-wrap">
                    <table className="arena-table">
                      <thead>
                        <tr>
                          <th scope="col">Step</th>
                          <th scope="col">Asset</th>
                          <th scope="col">Evento</th>
                          <th scope="col">Side</th>
                          <th scope="col">Prezzo</th>
                          <th scope="col">PnL (USDT)</th>
                          <th scope="col">Ret %</th>
                        </tr>
                      </thead>
                      <tbody>
                        {detail.recent_trades
                          .slice(-25)
                          .reverse()
                          .map((tr, idx) => (
                            <tr key={`${tr.step_idx}-${tr.event_type}-${idx}`}>
                              <th scope="row" className="mono-cell">
                                {tr.step_idx}
                              </th>
                              <td className="mono-cell">{tr.symbol ?? detail.symbol}</td>
                              <td>{tr.event_type}</td>
                              <td>{tr.side > 0 ? 'LONG' : tr.side < 0 ? 'SHORT' : 'FLAT'}</td>
                              <td className="mono-cell">{formatFixed(tr.price, 2)}</td>
                              <td
                                className={`mono-cell ${tr.realized_pnl >= 0 ? 'val-positive' : 'val-negative'}`}
                              >
                                {formatFixed(tr.realized_pnl, 4)}
                              </td>
                              <td
                                className={`mono-cell ${tr.return_pct >= 0 ? 'val-positive' : 'val-negative'}`}
                              >
                                {formatPct(tr.return_pct, 2)}
                              </td>
                            </tr>
                          ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </section>
            </>
          )}
        </div>

        {detail && (
          <footer className="inspector-footer">
            <button
              type="button"
              className="btn-chip"
              onClick={() => {
                onFocusOnChart(detail.bot_id);
                dialogRef.current?.close();
              }}
            >
              <Activity size={14} aria-hidden="true" />
              <span>Segui sul Grafico</span>
            </button>
            <button
              type="button"
              className="btn-action btn-primary"
              onClick={() => {
                onValidateBot(detail.bot_id);
                dialogRef.current?.close();
              }}
            >
              <ShieldCheck size={15} aria-hidden="true" />
              <span>Valida &amp; Esporta Questo Bot</span>
            </button>
          </footer>
        )}
      </div>
    </dialog>
  );
}
