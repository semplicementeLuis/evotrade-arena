import { useCallback, useEffect, useState } from 'react';
import { BotInspectorDialog } from './components/BotInspectorDialog';
import { CandlestickPanel } from './components/CandlestickPanel';
import { ControlPanel } from './components/ControlPanel';
import { EcologyTabs } from './components/EcologyTabs';
import { EquityCurvesPanel } from './components/EquityCurvesPanel';
import { HeaderBar } from './components/HeaderBar';
import { KpiStrip } from './components/KpiStrip';
import { LeaderboardTable } from './components/LeaderboardTable';
import { RoundBanner } from './components/RoundBanner';
import { useArenaStream } from './hooks/useArenaStream';
import type { BotDetailResponse } from './types/telemetry';

export function App() {
  const {
    telemetry,
    candles,
    health,
    wsStatus,
    finalists,
    metaPortfolio,
    checkpoints,
    checkpointBusy,
    checkpointNotice,
    roundsBusy,
    validationStatus,
    controlError,
    clearControlError,
    setPaused,
    setSpeed,
    setMutationRates,
    setSyntheticParams,
    configureRounds,
    completeRoundTurbo,
    triggerValidation,
    refreshFinalists,
    buildMetaPortfolio,
    saveCheckpoint,
    loadCheckpoint,
    fetchBotDetail,
  } = useArenaStream();

  const [selectedBotId, setSelectedBotId] = useState<string | null>(null);
  const [focusedBotDetail, setFocusedBotDetail] = useState<BotDetailResponse | null>(null);
  const [inspectedBotId, setInspectedBotId] = useState<string | null>(null);
  const [inspectedDetail, setInspectedDetail] = useState<BotDetailResponse | null>(null);
  const [inspectorLoading, setInspectorLoading] = useState<boolean>(false);

  const dataMode = telemetry?.data_mode ?? health?.data_mode ?? 'hybrid';
  const activeSymbol = telemetry?.symbol ?? health?.symbol ?? 'BTC/USDT';
  const autoLeaderBotId =
    telemetry?.leaderboard?.[0]?.bot_id ?? telemetry?.bots?.[0]?.bot_id ?? null;
  const effectiveFocusedBotId = selectedBotId ?? autoLeaderBotId;

  // Hydrate past trade history immediately when focused bot changes; live trades merge at 12 Hz via WS
  useEffect(() => {
    if (!effectiveFocusedBotId) {
      setFocusedBotDetail(null);
      return;
    }
    let cancelled = false;
    const loadFocused = async () => {
      const detail = await fetchBotDetail(effectiveFocusedBotId);
      if (!cancelled) {
        setFocusedBotDetail(detail);
      }
    };
    void loadFocused();
    const timer = window.setInterval(() => {
      void loadFocused();
    }, 3000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [effectiveFocusedBotId, fetchBotDetail]);

  const loadInspectedBot = useCallback(
    async (botId: string) => {
      setInspectorLoading(true);
      const detail = await fetchBotDetail(botId);
      setInspectedDetail(detail);
      setInspectorLoading(false);
    },
    [fetchBotDetail],
  );

  useEffect(() => {
    if (!inspectedBotId) {
      setInspectedDetail(null);
      return;
    }
    void loadInspectedBot(inspectedBotId);
  }, [inspectedBotId, loadInspectedBot]);

  const handleCloseInspector = useCallback(() => {
    setInspectedBotId(null);
  }, []);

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

        <RoundBanner
          roundStatus={telemetry?.round_status}
          measuredSps={health?.measured_steps_per_sec}
          busy={roundsBusy}
          onCompleteTurbo={() => {
            void completeRoundTurbo();
          }}
        />

        <div className="primary-grid">
          <div className="charts-column">
            <CandlestickPanel
              candles={candles}
              activeSymbol={activeSymbol}
              activeTimeframe={
                telemetry?.round_status?.enabled ? telemetry.round_status.timeframe : '1m'
              }
              recentTrades={telemetry?.recent_trades ?? []}
              focusedBotTrades={focusedBotDetail?.recent_trades}
              leaderboard={telemetry?.leaderboard ?? []}
              allBots={telemetry?.bots ?? []}
              selectedBotId={selectedBotId}
              onSelectBotId={setSelectedBotId}
              onInspectBotId={(id) => setInspectedBotId(id)}
            />
            <EquityCurvesPanel curves={telemetry?.equity_curves ?? []} />
          </div>

          <aside className="controls-column">
            <ControlPanel
              controls={telemetry?.controls ?? health?.controls}
              syntheticParams={telemetry?.synthetic_params ?? health?.synthetic_params}
              dataMode={dataMode}
              roundStatus={telemetry?.round_status}
              measuredSps={health?.measured_steps_per_sec}
              roundsBusy={roundsBusy}
              controlError={controlError}
              checkpoints={checkpoints}
              checkpointBusy={checkpointBusy}
              checkpointNotice={checkpointNotice}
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
              onConfigureRounds={(payload) => {
                void configureRounds(payload);
              }}
              onSaveCheckpoint={(name) => {
                void saveCheckpoint(name);
              }}
              onLoadCheckpoint={(filename) => {
                void loadCheckpoint(filename);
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
          onInspectBotId={(id) => setInspectedBotId(id)}
        />

        <EcologyTabs
          indicatorUsage={telemetry?.indicator_usage ?? {}}
          vitalStats={telemetry?.vital_stats}
          genealogy={telemetry?.genealogy ?? []}
          cryobank={telemetry?.cryobank}
          roundStatus={telemetry?.round_status}
          validationStatus={validationStatus}
          finalists={finalists}
          metaPortfolio={metaPortfolio}
          onTriggerValidation={(opts) => {
            void triggerValidation(opts);
          }}
          onRefreshFinalists={() => {
            void refreshFinalists();
          }}
          onBuildMetaPortfolio={(weighting) => {
            void buildMetaPortfolio(weighting);
          }}
        />
      </main>

      <BotInspectorDialog
        botId={inspectedBotId}
        detail={inspectedDetail}
        loading={inspectorLoading}
        onClose={handleCloseInspector}
        onRefresh={() => {
          if (inspectedBotId) {
            void loadInspectedBot(inspectedBotId);
          }
        }}
        onFocusOnChart={(id) => setSelectedBotId(id)}
        onValidateBot={(id) => {
          void triggerValidation({ bot_id: id, candidate_limit: 1, validation_bars: 2400 });
        }}
      />
    </div>
  );
}

export default App;
