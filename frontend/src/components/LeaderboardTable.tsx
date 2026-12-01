import { useState } from 'react';
import type { BotSummary } from '../types/telemetry';
import { formatFixed, safeNum } from '../utils/format';

interface LeaderboardTableProps {
  leaderboard: BotSummary[];
  allBots: BotSummary[];
  breedCounts: Record<string, number>;
  selectedBotId: string | null;
  onSelectBotId: (botId: string | null) => void;
}

function sideLabel(side: number): { text: string; cls: string } {
  if (side > 0) return { text: 'LONG', cls: 'side-long' };
  if (side < 0) return { text: 'SHORT', cls: 'side-short' };
  return { text: 'FLAT', cls: 'side-flat' };
}

export function LeaderboardTable({
  leaderboard,
  allBots,
  breedCounts,
  selectedBotId,
  onSelectBotId,
}: LeaderboardTableProps) {
  const [showAll, setShowAll] = useState<boolean>(false);
  const rows = showAll ? allBots : leaderboard;

  return (
    <section className="panel leaderboard-panel" aria-labelledby="leaderboard-heading">
      <div className="panel-header">
        <div>
          <h2 id="leaderboard-heading">Classifica Razze &amp; Bot</h2>
          <p className="panel-sub">
            Clicca un bot per visualizzare i suoi segnali sul grafico · Floor minimo 14/razza
          </p>
        </div>

        <div className="segmented-toggle" role="group" aria-label="Filtro maturità leaderboard">
          <button
            type="button"
            className={!showAll ? 'is-active' : ''}
            onClick={() => setShowAll(false)}
          >
            Solo Maturi ({leaderboard.length})
          </button>
          <button
            type="button"
            className={showAll ? 'is-active' : ''}
            onClick={() => setShowAll(true)}
          >
            Tutti ({allBots.length})
          </button>
        </div>
      </div>

      <div className="breed-floor-row" aria-label="Conteggio popolazione per razza">
        {Object.entries(breedCounts).map(([breed, count]) => (
          <span key={breed} className="breed-chip">
            <span>{breed}</span>
            <strong>{count}</strong>
          </span>
        ))}
      </div>

      <div
        tabIndex={0}
        role="region"
        aria-labelledby="leaderboard-heading"
        className="table-wrapper"
      >
        <table className="arena-table leaderboard-table">
          <thead>
            <tr>
              <th scope="col">Bot ID</th>
              <th scope="col">Razza</th>
              <th scope="col">Stato</th>
              <th scope="col">Side</th>
              <th scope="col">Gen</th>
              <th scope="col">Fitness</th>
              <th scope="col">Equity (USDT)</th>
              <th scope="col">Trade Chiusi</th>
              <th scope="col">Età (1m)</th>
            </tr>
          </thead>
          <tbody>
            {rows.length === 0 ? (
              <tr>
                <td colSpan={9} className="empty-cell">
                  {showAll
                    ? 'Nessun bot disponibile al momento.'
                    : 'Nessun bot ha ancora superato il maturity gate (passa a "Tutti" per monitorare i candidati).'}
                </td>
              </tr>
            ) : (
              rows.map((bot) => {
                const side = sideLabel(bot.position_side);
                const isSelected = selectedBotId === bot.bot_id;
                return (
                  <tr
                    key={bot.bot_id}
                    className={isSelected ? 'row-selected' : ''}
                    onClick={() => onSelectBotId(isSelected ? null : bot.bot_id)}
                  >
                    <th scope="row" className="mono-cell">
                      {bot.bot_id}
                    </th>
                    <td>{bot.breed}</td>
                    <td>
                      <span className={`pill-sm ${bot.mature ? 'pill-mature' : 'pill-newborn'}`}>
                        {bot.mature ? 'Maturo' : 'Giovane'}
                      </span>
                    </td>
                    <td>
                      <span className={`pill-sm ${side.cls}`}>{side.text}</span>
                    </td>
                    <td className="mono-cell">{bot.generation}</td>
                    <td className="mono-cell">{formatFixed(bot.fitness, 4)}</td>
                    <td
                      className={`mono-cell ${safeNum(bot.equity) >= 100 ? 'val-positive' : 'val-negative'}`}
                    >
                      {formatFixed(bot.equity, 2)}
                    </td>
                    <td className="mono-cell">{bot.closed_trades}</td>
                    <td className="mono-cell">{bot.age_candles}</td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}
