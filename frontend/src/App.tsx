import { useState } from 'react';
import { CandlestickPanel } from './components/CandlestickPanel';
import { ControlPanel } from './components/ControlPanel';
import { EcologyTabs } from './components/EcologyTabs';
import { EquityCurvesPanel } from './components/EquityCurvesPanel';
import { HeaderBar } from './components/HeaderBar';
import { KpiStrip } from './components/KpiStrip';
import { LeaderboardTable } from './components/LeaderboardTable';
import { useArenaStream } from './hooks/useArenaStream';

export function App() {
  const {
    telemetry,
    candles,
    health,
    wsStatus,
    finalists,
    validationStatus,
    controlError,
    clearControlError,
    setPaused,
    setSpeed,
    setMutationRates,
    setSyntheticParams,
    triggerValidation,
    refreshFinalists,
  } = useArenaStream();

  const [selectedBotId, setSelectedBotId] = useState<string | null>(null);
  const dataMode = telemetry?.data_mode ?? health?.data_mode ?? 'hybrid';

  return (
    <div className="arena-shell">
      <HeaderBar
        telemetry={telemetry}
        health={health}
        wsStatus={wsStatus}
        onTogglePause={(next) => {
          void setPaused(next);
        }}
      />

      <main className="arena-main">
        <KpiStrip telemetry={telemetry} />

        <div className="primary-grid">
          <div className="charts-column">
            <CandlestickPanel
              candles={candles}
              recentTrades={telemetry?.recent_trades ?? []}
              leaderboard={telemetry?.leaderboard ?? []}
              allBots={telemetry?.bots ?? []}
              selectedBotId={selectedBotId}
              onSelectBotId={setSelectedBotId}
            />
            <EquityCurvesPanel curves={telemetry?.equity_curves ?? []} />
          </div>

          <aside className="controls-column">
            <ControlPanel
              controls={telemetry?.controls ?? health?.controls}
              syntheticParams={telemetry?.synthetic_params ?? health?.synthetic_params}
              dataMode={dataMode}
              controlError={controlError}
              onClearError={clearControlError}
              onSetPaused={(paused) => {
                void setPaused(paused);
              }}
              onSetSpeed={(speed) => {
                void setSpeed(speed);
              }}
              onSetMutation={(rates) => {
                void setMutationRates(rates);
              }}
              onSetSynthetic={(params) => {
                void setSyntheticParams(params);
              }}
            />
          </aside>
        </div>

        <LeaderboardTable
          leaderboard={telemetry?.leaderboard ?? []}
          allBots={telemetry?.bots ?? []}
          breedCounts={telemetry?.breed_counts ?? {}}
          selectedBotId={selectedBotId}
          onSelectBotId={setSelectedBotId}
        />

        <EcologyTabs
          indicatorUsage={telemetry?.indicator_usage ?? {}}
          vitalStats={telemetry?.vital_stats}
          genealogy={telemetry?.genealogy ?? []}
          cryobank={telemetry?.cryobank}
          validationStatus={validationStatus}
          finalists={finalists}
          onTriggerValidation={(opts) => {
            void triggerValidation(opts);
          }}
          onRefreshFinalists={() => {
            void refreshFinalists();
          }}
        />
      </main>
    </div>
  );
}

export default App;
