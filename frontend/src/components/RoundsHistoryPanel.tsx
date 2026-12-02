import { Award, Database, History } from 'lucide-react';
import type { RoundStatus } from '../types/telemetry';
import { formatFixed } from '../utils/format';

interface RoundsHistoryPanelProps {
  roundStatus: RoundStatus | undefined;
}

export function RoundsHistoryPanel({ roundStatus }: RoundsHistoryPanelProps) {
  const history = roundStatus?.history ?? [];
  const careers = roundStatus?.top_careers ?? [];
  const availability = Object.entries(roundStatus?.availability ?? {});

  return (
    <div className="rounds-history-stack">
      <section className="rounds-subblock" aria-label="Copertura dati storici reali">
        <div className="title-with-icon">
          <Database size={16} aria-hidden="true" />
          <h3>Copertura Dati Reali su Disco ({roundStatus?.timeframe ?? '15m'})</h3>
        </div>
        {availability.length === 0 ? (
          <p className="panel-sub">
            Attiva la Modalità Round Infiniti nei Controlli per scansionare automaticamente i dati
            storici reali disponibili sul server.
          </p>
        ) : (
          <div className="coverage-grid">
            {availability.map(([sym, info]) => (
              <article key={sym} className="coverage-card">
                <div className="coverage-head">
                  <strong>{sym}</strong>
                  <span className="pill-sm pill-mature">{info.source}</span>
                </div>
                <div className="coverage-body">
                  <span className="mono-val">
                    {formatFixed(info.days, 1)} giorni ({info.bars.toLocaleString()} barre)
                  </span>
                  <span className="coverage-dates">
                    {info.first_date} → {info.last_date}
                  </span>
                  <span className="coverage-split">
                    Train: {info.train_bars.toLocaleString()} · Holdout OOS:{' '}
                    {info.oos_holdout_bars.toLocaleString()}
                  </span>
                </div>
              </article>
            ))}
          </div>
        )}
      </section>

      <section className="rounds-subblock" aria-label="Storico round completati">
        <div className="title-with-icon">
          <History size={16} aria-hidden="true" />
          <h3>Storico Round Completati ({history.length})</h3>
        </div>
        <div tabIndex={0} role="region" aria-label="Tabella storico round" className="table-wrapper">
          <table className="arena-table">
            <thead>
              <tr>
                <th scope="col">Round</th>
                <th scope="col">Asset</th>
                <th scope="col">TF</th>
                <th scope="col">Finestra Reale</th>
                <th scope="col">Regime</th>
                <th scope="col">Sopravvissuti</th>
                <th scope="col">Equity Media</th>
                <th scope="col">Equity Max</th>
                <th scope="col">Miglior Bot</th>
                <th scope="col">Durata</th>
              </tr>
            </thead>
            <tbody>
              {history.length === 0 ? (
                <tr>
                  <td colSpan={10} className="empty-cell">
                    Nessun round completato ancora. Alla fine di ogni periodo i sopravvissuti si
                    riproducono e il riepilogo appare qui.
                  </td>
                </tr>
              ) : (
                history
                  .slice()
                  .reverse()
                  .map((rec) => (
                    <tr key={`${rec.round_number}-${rec.symbol}-${rec.window_start}`}>
                      <th scope="row" className="mono-cell">
                        #{rec.round_number}
                      </th>
                      <td className="mono-cell">{rec.symbol}</td>
                      <td className="mono-cell">{rec.timeframe}</td>
                      <td className="mono-cell">
                        {rec.window_start} → {rec.window_end} ({formatFixed(rec.effective_days, 1)}g)
                      </td>
                      <td>{rec.dominant_regime}</td>
                      <td className="mono-cell">
                        {rec.survivors_count}/{rec.population_size}
                      </td>
                      <td className="mono-cell">{formatFixed(rec.mean_equity, 2)} U</td>
                      <td className="mono-cell">{formatFixed(rec.max_equity, 2)} U</td>
                      <td className="mono-cell">
                        {rec.best_bot_id} ({rec.best_breed})
                      </td>
                      <td className="mono-cell">{formatFixed(rec.duration_sec, 1)}s</td>
                    </tr>
                  ))
              )}
            </tbody>
          </table>
        </div>
      </section>

      <section className="rounds-subblock" aria-label="Veterani multi-round">
        <div className="title-with-icon">
          <Award size={16} aria-hidden="true" />
          <h3>Veterani Multi-Round (Carriera Élite)</h3>
        </div>
        <div
          tabIndex={0}
          role="region"
          aria-label="Tabella veterani multi-round"
          className="table-wrapper"
        >
          <table className="arena-table">
            <thead>
              <tr>
                <th scope="col">Bot ID</th>
                <th scope="col">Razza</th>
                <th scope="col">Round Giocati</th>
                <th scope="col">Sopravvissuti</th>
                <th scope="col">Fitness Media</th>
                <th scope="col">Best Equity</th>
                <th scope="col">Ultima Equity</th>
                <th scope="col">Ultimo Round</th>
              </tr>
            </thead>
            <tbody>
              {careers.length === 0 ? (
                <tr>
                  <td colSpan={8} className="empty-cell">
                    I veterani appariranno dopo il completamento del primo round.
                  </td>
                </tr>
              ) : (
                careers.map((c) => (
                  <tr key={c.bot_id}>
                    <th scope="row" className="mono-cell">
                      {c.bot_id}
                    </th>
                    <td>{c.breed}</td>
                    <td className="mono-cell">{c.rounds_played}</td>
                    <td className="mono-cell">{c.rounds_survived}</td>
                    <td className="mono-cell">{formatFixed(c.avg_fitness, 4)}</td>
                    <td className="mono-cell">{formatFixed(c.best_equity, 2)} U</td>
                    <td className="mono-cell">{formatFixed(c.last_equity, 2)} U</td>
                    <td className="mono-cell">#{c.last_round}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
