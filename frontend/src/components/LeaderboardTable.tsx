import { useMemo, useState } from 'react';
import { ArrowDown, ArrowUp, ArrowUpDown, Eye, Search } from 'lucide-react';
import type { BotSummary } from '../types/telemetry';
import { formatFixed, safeNum } from '../utils/format';

interface LeaderboardTableProps {
  leaderboard: BotSummary[];
  allBots: BotSummary[];
  breedCounts: Record<string, number>;
  selectedBotId: string | null;
  onSelectBotId: (botId: string | null) => void;
  onInspectBotId: (botId: string) => void;
}

type SortKey =
  | 'bot_id'
  | 'breed'
  | 'generation'
  | 'fitness'
  | 'equity'
  | 'closed_trades'
  | 'age_candles';
type SortDir = 'ascending' | 'descending';

const textCollator = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' });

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
  onInspectBotId,
}: LeaderboardTableProps) {
  const [showAll, setShowAll] = useState<boolean>(false);
  const [breedFilter, setBreedFilter] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [sortKey, setSortKey] = useState<SortKey>('fitness');
  const [sortDir, setSortDir] = useState<SortDir>('descending');
  const [sortAnnouncement, setSortAnnouncement] = useState<string>('');

  const baseRows = showAll ? allBots : leaderboard;

  const filteredAndSorted = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    const filtered = baseRows.filter((bot) => {
      if (breedFilter && bot.breed !== breedFilter) return false;
      if (q && !bot.bot_id.toLowerCase().includes(q) && !bot.breed.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });

    const factor = sortDir === 'ascending' ? 1 : -1;
    return filtered.slice().sort((a, b) => {
      if (sortKey === 'bot_id' || sortKey === 'breed') {
        return factor * textCollator.compare(String(a[sortKey]), String(b[sortKey]));
      }
      return factor * (safeNum(a[sortKey]) - safeNum(b[sortKey]));
    });
  }, [baseRows, breedFilter, searchQuery, sortKey, sortDir]);

  const handleSort = (key: SortKey, label: string) => {
    const nextDir: SortDir =
      sortKey === key ? (sortDir === 'ascending' ? 'descending' : 'ascending') : 'descending';
    setSortKey(key);
    setSortDir(nextDir);
    setSortAnnouncement(
      `Ordinato per ${label}, ${nextDir === 'ascending' ? 'crescente' : 'decrescente'}, ${filteredAndSorted.length} righe`,
    );
  };

  const renderSortIcon = (key: SortKey) => {
    if (sortKey !== key) return <ArrowUpDown size={12} aria-hidden="true" className="sort-icon" />;
    return sortDir === 'ascending' ? (
      <ArrowUp size={12} aria-hidden="true" className="sort-icon is-active" />
    ) : (
      <ArrowDown size={12} aria-hidden="true" className="sort-icon is-active" />
    );
  };

  return (
    <section className="panel leaderboard-panel" aria-labelledby="leaderboard-heading">
      <div className="panel-header">
        <div>
          <h2 id="leaderboard-heading">Classifica Razze &amp; Bot</h2>
          <p className="panel-sub">
            Clicca una riga per seguire i segnali sul grafico o premi Ispeziona per aprire genoma e
            breakdown · Floor minimo 10%/razza
          </p>
        </div>

        <div className="leaderboard-tools">
          <div className="search-input-wrap">
            <Search size={14} aria-hidden="true" />
            <input
              type="search"
              className="search-input"
              placeholder="Cerca bot_id o razza..."
              aria-label="Filtra bot per ID o razza"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
            />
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
      </div>

      <div className="breed-floor-row" role="group" aria-label="Filtra popolazione per razza">
        <button
          type="button"
          className={`breed-chip breed-filter-btn ${breedFilter === null ? 'is-active' : ''}`}
          onClick={() => setBreedFilter(null)}
        >
          <span>Tutte</span>
          <strong>{baseRows.length}</strong>
        </button>
        {Object.entries(breedCounts).map(([breed, count]) => (
          <button
            key={breed}
            type="button"
            className={`breed-chip breed-filter-btn ${breedFilter === breed ? 'is-active' : ''}`}
            onClick={() => setBreedFilter(breedFilter === breed ? null : breed)}
          >
            <span>{breed}</span>
            <strong>{count}</strong>
          </button>
        ))}
      </div>

      <p role="status" className="sr-only">
        {sortAnnouncement}
      </p>

      <div
        tabIndex={0}
        role="region"
        aria-labelledby="leaderboard-heading"
        className="table-wrapper"
      >
        <table className="arena-table leaderboard-table">
          <caption className="sr-only">Classifica dei bot ordinabile per colonna</caption>
          <thead>
            <tr>
              <th scope="col" aria-sort={sortKey === 'bot_id' ? sortDir : undefined}>
                <button
                  type="button"
                  className="th-sort-btn"
                  aria-description="Sortable"
                  onClick={() => handleSort('bot_id', 'Bot ID')}
                >
                  <span>Bot ID</span>
                  {renderSortIcon('bot_id')}
                </button>
              </th>
              <th scope="col" aria-sort={sortKey === 'breed' ? sortDir : undefined}>
                <button
                  type="button"
                  className="th-sort-btn"
                  aria-description="Sortable"
                  onClick={() => handleSort('breed', 'Razza')}
                >
                  <span>Razza</span>
                  {renderSortIcon('breed')}
                </button>
              </th>
              <th scope="col">Stato</th>
              <th scope="col">Side</th>
              <th scope="col" aria-sort={sortKey === 'generation' ? sortDir : undefined}>
                <button
                  type="button"
                  className="th-sort-btn"
                  aria-description="Sortable"
                  onClick={() => handleSort('generation', 'Generazione')}
                >
                  <span>Gen</span>
                  {renderSortIcon('generation')}
                </button>
              </th>
              <th scope="col" aria-sort={sortKey === 'fitness' ? sortDir : undefined}>
                <button
                  type="button"
                  className="th-sort-btn"
                  aria-description="Sortable"
                  onClick={() => handleSort('fitness', 'Fitness')}
                >
                  <span>Fitness</span>
                  {renderSortIcon('fitness')}
                </button>
              </th>
              <th scope="col" aria-sort={sortKey === 'equity' ? sortDir : undefined}>
                <button
                  type="button"
                  className="th-sort-btn"
                  aria-description="Sortable"
                  onClick={() => handleSort('equity', 'Equity')}
                >
                  <span>Equity (USDT)</span>
                  {renderSortIcon('equity')}
                </button>
              </th>
              <th scope="col" aria-sort={sortKey === 'closed_trades' ? sortDir : undefined}>
                <button
                  type="button"
                  className="th-sort-btn"
                  aria-description="Sortable"
                  onClick={() => handleSort('closed_trades', 'Trade Chiusi')}
                >
                  <span>Trade Chiusi</span>
                  {renderSortIcon('closed_trades')}
                </button>
              </th>
              <th scope="col" aria-sort={sortKey === 'age_candles' ? sortDir : undefined}>
                <button
                  type="button"
                  className="th-sort-btn"
                  aria-description="Sortable"
                  onClick={() => handleSort('age_candles', 'Età')}
                >
                  <span>Età (1m)</span>
                  {renderSortIcon('age_candles')}
                </button>
              </th>
              <th scope="col">Azioni</th>
            </tr>
          </thead>
          <tbody>
            {filteredAndSorted.length === 0 ? (
              <tr>
                <td colSpan={10} className="empty-cell">
                  {baseRows.length === 0
                    ? showAll
                      ? 'Nessun bot disponibile al momento.'
                      : 'Nessun bot ha ancora superato il maturity gate (passa a "Tutti" per monitorare i candidati).'
                    : 'Nessun bot corrisponde ai filtri selezionati.'}
                </td>
              </tr>
            ) : (
              filteredAndSorted.map((bot) => {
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
                    <td>
                      <button
                        type="button"
                        className="btn-chip btn-inspect-row"
                        onClick={(e) => {
                          e.stopPropagation();
                          onInspectBotId(bot.bot_id);
                        }}
                      >
                        <Eye size={13} aria-hidden="true" />
                        <span>Ispeziona</span>
                      </button>
                    </td>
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
