import { useEffect, useMemo, useState } from 'react';
import { AlertCircle, Clock, Flame, FolderOpen, Save, Sliders } from 'lucide-react';
import type {
  CheckpointSummary,
  ControlsState,
  DataMode,
  RoundStatus,
  RoundsConfigurePayload,
  SyntheticParamsState,
} from '../types/telemetry';
import { formatFixed, safeNum } from '../utils/format';

interface ControlPanelProps {
  controls: ControlsState | undefined;
  syntheticParams: SyntheticParamsState | undefined;
  dataMode: DataMode;
  roundStatus: RoundStatus | undefined;
  measuredSps?: number;
  roundsBusy: boolean;
  controlError: string | null;
  checkpoints: CheckpointSummary[];
  checkpointBusy: boolean;
  checkpointNotice: string | null;
  onClearError: () => void;
  onSetPaused: (paused: boolean) => void;
  onSetSpeed: (speed: number) => void;
  onSetMutation: (rates: {
    small_mutation_rate?: number;
    large_mutation_rate?: number;
    crossover_rate?: number;
  }) => void;
  onSetSynthetic: (params: Partial<SyntheticParamsState>) => void;
  onConfigureRounds: (payload: RoundsConfigurePayload) => void;
  onSaveCheckpoint: (name?: string) => void;
  onLoadCheckpoint: (filename: string) => void;
}

const SPEED_PRESETS = [0.5, 1.0, 2.0, 5.0, 10.0];
const TIMEFRAME_OPTIONS = ['1m', '5m', '10m', '15m', '30m', '1h', '2h', '4h', '5h', '1d'] as const;
const TIMEFRAME_MS: Record<string, number> = {
  '1m': 60_000,
  '5m': 300_000,
  '10m': 600_000,
  '15m': 900_000,
  '30m': 1_800_000,
  '1h': 3_600_000,
  '2h': 7_200_000,
  '4h': 14_400_000,
  '5h': 18_000_000,
  '1d': 86_400_000,
};
const PERIOD_PRESETS = [7, 14, 30, 90, 180, 365];
const DEFAULT_SYMBOLS = ['BTC/USDT', 'ETH/USDT', 'SOL/USDT'];

function formatHumanDuration(seconds: number): string {
  const s = Math.max(0, safeNum(seconds, 0));
  if (s < 1) return '< 1s';
  if (s < 60) return `~${Math.round(s)}s`;
  if (s < 3600) {
    const mins = Math.floor(s / 60);
    const rem = Math.round(s % 60);
    return rem > 0 ? `~${mins}m ${rem}s` : `~${mins}m`;
  }
  const hrs = Math.floor(s / 3600);
  const mins = Math.round((s % 3600) / 60);
  return `~${hrs}h ${mins}m`;
}

export function ControlPanel({
  controls,
  syntheticParams,
  dataMode,
  roundStatus,
  measuredSps,
  roundsBusy,
  controlError,
  checkpoints,
  checkpointBusy,
  checkpointNotice,
  onClearError,
  onSetPaused,
  onSetSpeed,
  onSetMutation,
  onSetSynthetic,
  onConfigureRounds,
  onSaveCheckpoint,
  onLoadCheckpoint,
}: ControlPanelProps) {
  const paused = controls?.paused ?? false;
  const [ckptName, setCkptName] = useState<string>('');
  const [speedDraft, setSpeedDraft] = useState<number>(safeNum(controls?.speed_multiplier, 1.0));
  const [smallMut, setSmallMut] = useState<number>(safeNum(controls?.small_mutation_rate, 0.8));
  const [largeMut, setLargeMut] = useState<number>(safeNum(controls?.large_mutation_rate, 0.12));
  const [crossover, setCrossover] = useState<number>(safeNum(controls?.crossover_rate, 0.65));

  const [roundsEnabledDraft, setRoundsEnabledDraft] = useState<boolean>(
    roundStatus?.enabled ?? false,
  );
  const [tfDraft, setTfDraft] = useState<string>(roundStatus?.timeframe ?? '15m');
  const [periodDaysDraft, setPeriodDaysDraft] = useState<number>(
    safeNum(roundStatus?.period_days, 30),
  );
  const [symbolsDraft, setSymbolsDraft] = useState<string[]>(
    roundStatus?.symbols?.length ? roundStatus.symbols : DEFAULT_SYMBOLS,
  );
  const [turboRoundDraft, setTurboRoundDraft] = useState<boolean>(
    roundStatus?.turbo_round ?? true,
  );
  const [infiniteRoundsDraft, setInfiniteRoundsDraft] = useState<boolean>(
    roundStatus?.infinite_rounds ?? true,
  );
  const [roundsSyncedOnce, setRoundsSyncedOnce] = useState<boolean>(false);

  const [volScale, setVolScale] = useState<number>(safeNum(syntheticParams?.volatility_scale, 1.0));
  const [jumpIntensity, setJumpIntensity] = useState<number>(
    safeNum(syntheticParams?.jump_intensity, 1.0),
  );
  const [jumpScale, setJumpScale] = useState<number>(safeNum(syntheticParams?.jump_scale, 1.0));
  const [spreadScale, setSpreadScale] = useState<number>(
    safeNum(syntheticParams?.spread_scale, 1.0),
  );

  useEffect(() => {
    if (roundStatus && !roundsSyncedOnce) {
      setRoundsEnabledDraft(roundStatus.enabled);
      setTfDraft(roundStatus.timeframe || '15m');
      setPeriodDaysDraft(safeNum(roundStatus.period_days, 30));
      if (roundStatus.symbols?.length) {
        setSymbolsDraft(roundStatus.symbols);
      }
      setTurboRoundDraft(roundStatus.turbo_round);
      setInfiniteRoundsDraft(roundStatus.infinite_rounds);
      setRoundsSyncedOnce(true);
    }
  }, [roundStatus, roundsSyncedOnce]);

  const liveEstimate = useMemo(() => {
    const tfMs = TIMEFRAME_MS[tfDraft] ?? 900_000;
    const days = Math.max(0.25, safeNum(periodDaysDraft, 30));
    const bars = Math.max(10, Math.round((days * 86_400_000) / tfMs));
    const baseSps = safeNum(measuredSps, 20);
    const rate = turboRoundDraft ? Math.max(baseSps, 100) : Math.max(baseSps, 1);
    const seconds = bars / rate;
    const warnings: string[] = [];
    if (bars > 25_000) {
      warnings.push(
        `Round lungo (${bars.toLocaleString()} barre): scegli un timeframe più grande (15m, 1h o 4h) per evolvere più round.`,
      );
    }
    if (bars < 80) {
      warnings.push(
        `Poche barre (${bars}): i bot potrebbero fare pochi trade. Riduci il timeframe o aumenta i giorni.`,
      );
    }
    if (seconds > 600) {
      warnings.push(
        `Durata stimata ${formatHumanDuration(seconds)}: attiva Turbo Round o alza il timeframe.`,
      );
    }
    return {
      bars,
      rate,
      seconds,
      human: formatHumanDuration(seconds),
      warnings,
    };
  }, [measuredSps, periodDaysDraft, tfDraft, turboRoundDraft]);

  const toggleSymbol = (sym: string) => {
    setSymbolsDraft((prev) => {
      if (prev.includes(sym)) {
        if (prev.length <= 1) return prev;
        return prev.filter((s) => s !== sym);
      }
      return [...prev, sym];
    });
  };

  useEffect(() => {
    if (controls) {
      setSpeedDraft(safeNum(controls.speed_multiplier, 1.0));
      setSmallMut(safeNum(controls.small_mutation_rate, 0.8));
      setLargeMut(safeNum(controls.large_mutation_rate, 0.12));
      setCrossover(safeNum(controls.crossover_rate, 0.65));
    }
  }, [controls]);

  useEffect(() => {
    if (syntheticParams) {
      setVolScale(safeNum(syntheticParams.volatility_scale, 1.0));
      setJumpIntensity(safeNum(syntheticParams.jump_intensity, 1.0));
      setJumpScale(safeNum(syntheticParams.jump_scale, 1.0));
      setSpreadScale(safeNum(syntheticParams.spread_scale, 1.0));
    }
  }, [syntheticParams]);

  const isHistoricalOnly = dataMode === 'historical_only';

  return (
    <section className="panel control-panel" aria-label="Controlli interattivi simulazione">
      <div className="panel-header">
        <div className="title-with-icon">
          <Sliders size={18} aria-hidden="true" />
          <h2>Controlli Live Arena</h2>
        </div>
        <button
          type="button"
          className={`btn-action ${paused ? 'btn-primary' : 'btn-warn'}`}
          onClick={() => onSetPaused(!paused)}
        >
          {paused ? 'Riprendi Simulazione' : 'Metti in Pausa'}
        </button>
      </div>

      {controlError && (
        <div className="alert-banner" role="alert">
          <AlertCircle size={16} aria-hidden="true" />
          <span>{controlError}</span>
          <button type="button" className="alert-dismiss" onClick={onClearError}>
            Chiudi
          </button>
        </div>
      )}

      <div className="control-group rounds-config-group">
        <div className="control-label-row">
          <div className="title-with-icon">
            <Flame size={15} aria-hidden="true" />
            <h3>Modalità Round Infiniti</h3>
          </div>
          <label className="inline-toggle">
            <input
              type="checkbox"
              checked={roundsEnabledDraft}
              onChange={(e) => {
                const next = e.target.checked;
                setRoundsEnabledDraft(next);
                if (!next && roundStatus?.enabled) {
                  onConfigureRounds({ enabled: false });
                }
              }}
            />
            <span>{roundsEnabledDraft ? 'Attiva' : 'Disattiva'}</span>
          </label>
        </div>

        <p className="panel-sub">
          Battle Royale su finestre storiche reali: zero respawn intra-round, selezione e
          riproduzione a fine periodo in loop infinito.
        </p>

        <div className="rounds-subsection">
          <span className="sub-label">Timeframe Candele</span>
          <div className="tf-grid">
            {TIMEFRAME_OPTIONS.map((tf) => (
              <button
                key={tf}
                type="button"
                className={`btn-chip ${tfDraft === tf ? 'is-active' : ''}`}
                onClick={() => setTfDraft(tf)}
              >
                {tf}
              </button>
            ))}
          </div>
        </div>

        <div className="rounds-subsection">
          <div className="control-label-row">
            <label htmlFor="round-period-input" className="sub-label">
              Periodo Round (giorni)
            </label>
            <input
              id="round-period-input"
              type="number"
              className="period-number-input"
              min={1}
              max={1825}
              step={1}
              value={periodDaysDraft}
              onChange={(e) => setPeriodDaysDraft(Math.max(1, Number(e.target.value) || 1))}
            />
          </div>
          <div className="preset-row">
            {PERIOD_PRESETS.map((days) => (
              <button
                key={days}
                type="button"
                className={`btn-chip ${Math.abs(periodDaysDraft - days) < 0.5 ? 'is-active' : ''}`}
                onClick={() => setPeriodDaysDraft(days)}
              >
                {days}g
              </button>
            ))}
          </div>
        </div>

        <div className="rounds-subsection">
          <span className="sub-label">Asset Storici Reali</span>
          <div className="preset-row">
            {DEFAULT_SYMBOLS.map((sym) => (
              <button
                key={sym}
                type="button"
                className={`btn-chip ${symbolsDraft.includes(sym) ? 'is-active' : ''}`}
                onClick={() => toggleSymbol(sym)}
              >
                {sym.replace('/USDT', '')}
              </button>
            ))}
          </div>
        </div>

        <div className="rounds-toggles-row">
          <label className="inline-toggle">
            <input
              type="checkbox"
              checked={turboRoundDraft}
              onChange={(e) => setTurboRoundDraft(e.target.checked)}
            />
            <span>Turbo Round</span>
          </label>
          <label className="inline-toggle">
            <input
              type="checkbox"
              checked={infiniteRoundsDraft}
              onChange={(e) => setInfiniteRoundsDraft(e.target.checked)}
            />
            <span>Round Infiniti</span>
          </label>
        </div>

        <div className="eta-box" role="status" aria-live="polite">
          <div className="eta-box-head">
            <Clock size={14} aria-hidden="true" />
            <strong>Stima 1 Round: {liveEstimate.human}</strong>
          </div>
          <div className="eta-box-meta mono-val">
            <span>{liveEstimate.bars.toLocaleString()} barre</span>
            <span>·</span>
            <span>~{formatFixed(liveEstimate.rate, 0)} barre/s</span>
            <span>·</span>
            <span>{turboRoundDraft ? 'Turbo' : 'Live'}</span>
          </div>
          {liveEstimate.warnings.map((w, idx) => (
            <p key={idx} className="eta-warning">
              ⚠ {w}
            </p>
          ))}
        </div>

        <button
          type="button"
          className="btn-action btn-primary btn-full"
          disabled={roundsBusy}
          onClick={() => {
            setRoundsEnabledDraft(true);
            onConfigureRounds({
              enabled: true,
              timeframe: tfDraft,
              period_days: periodDaysDraft,
              symbols: symbolsDraft,
              turbo_round: turboRoundDraft,
              infinite_rounds: infiniteRoundsDraft,
              restart_now: true,
            });
          }}
        >
          {roundsBusy
            ? 'Avvio Round...'
            : roundStatus?.enabled
              ? 'Applica & Riavvia Round'
              : 'Avvia Modalità Round Infiniti'}
        </button>
      </div>

      <div className="control-group">
        <div className="control-label-row">
          <label htmlFor="speed-slider">Velocità Simulazione</label>
          <span className="mono-val">{formatFixed(speedDraft, 2, 1)}x</span>
        </div>
        <input
          id="speed-slider"
          type="range"
          min={0.25}
          max={20}
          step={0.25}
          value={speedDraft}
          onChange={(e) => setSpeedDraft(Number(e.target.value))}
          onMouseUp={() => onSetSpeed(speedDraft)}
          onTouchEnd={() => onSetSpeed(speedDraft)}
          onKeyUp={() => onSetSpeed(speedDraft)}
        />
        <div className="preset-row">
          {SPEED_PRESETS.map((preset) => (
            <button
              key={preset}
              type="button"
              className={`btn-chip ${Math.abs(speedDraft - preset) < 0.01 ? 'is-active' : ''}`}
              onClick={() => {
                setSpeedDraft(preset);
                onSetSpeed(preset);
              }}
            >
              {preset}x
            </button>
          ))}
        </div>
      </div>

      <div className="control-group">
        <h3>Tassi Mutazione &amp; Crossover (Prole Futura)</h3>

        <div className="slider-row">
          <div className="control-label-row">
            <label htmlFor="small-mut-slider">Mutazione Fine</label>
            <span className="mono-val">{formatFixed(safeNum(smallMut) * 100, 0)}%</span>
          </div>
          <input
            id="small-mut-slider"
            type="range"
            min={0}
            max={1}
            step={0.01}
            value={smallMut}
            onChange={(e) => setSmallMut(Number(e.target.value))}
            onMouseUp={() => onSetMutation({ small_mutation_rate: smallMut })}
            onTouchEnd={() => onSetMutation({ small_mutation_rate: smallMut })}
            onKeyUp={() => onSetMutation({ small_mutation_rate: smallMut })}
          />
        </div>

        <div className="slider-row">
          <div className="control-label-row">
            <label htmlFor="large-mut-slider">Mutazione Esplorativa</label>
            <span className="mono-val">{formatFixed(safeNum(largeMut) * 100, 0)}%</span>
          </div>
          <input
            id="large-mut-slider"
            type="range"
            min={0}
            max={1}
            step={0.01}
            value={largeMut}
            onChange={(e) => setLargeMut(Number(e.target.value))}
            onMouseUp={() => onSetMutation({ large_mutation_rate: largeMut })}
            onTouchEnd={() => onSetMutation({ large_mutation_rate: largeMut })}
            onKeyUp={() => onSetMutation({ large_mutation_rate: largeMut })}
          />
        </div>

        <div className="slider-row">
          <div className="control-label-row">
            <label htmlFor="crossover-slider">Crossover Intra-Razza</label>
            <span className="mono-val">{formatFixed(safeNum(crossover) * 100, 0)}%</span>
          </div>
          <input
            id="crossover-slider"
            type="range"
            min={0}
            max={1}
            step={0.01}
            value={crossover}
            onChange={(e) => setCrossover(Number(e.target.value))}
            onMouseUp={() => onSetMutation({ crossover_rate: crossover })}
            onTouchEnd={() => onSetMutation({ crossover_rate: crossover })}
            onKeyUp={() => onSetMutation({ crossover_rate: crossover })}
          />
        </div>
      </div>

      <div className="control-group">
        <h3>Parametri Mercato Sintetico</h3>
        {isHistoricalOnly && (
          <p className="mode-note">
            Modalità <code>historical_only</code> attiva: i parametri sintetici sono disabilitati.
          </p>
        )}

        <div className="slider-row">
          <div className="control-label-row">
            <label htmlFor="vol-scale-slider">Scala Volatilità (GARCH)</label>
            <span className="mono-val">{formatFixed(volScale, 2, 1)}x</span>
          </div>
          <input
            id="vol-scale-slider"
            type="range"
            min={0.2}
            max={3.5}
            step={0.05}
            disabled={isHistoricalOnly}
            value={volScale}
            onChange={(e) => setVolScale(Number(e.target.value))}
            onMouseUp={() => onSetSynthetic({ volatility_scale: volScale })}
            onTouchEnd={() => onSetSynthetic({ volatility_scale: volScale })}
            onKeyUp={() => onSetSynthetic({ volatility_scale: volScale })}
          />
        </div>

        <div className="slider-row">
          <div className="control-label-row">
            <label htmlFor="jump-int-slider">Intensità Shock / Jump</label>
            <span className="mono-val">{formatFixed(jumpIntensity, 2, 1)}</span>
          </div>
          <input
            id="jump-int-slider"
            type="range"
            min={0}
            max={5}
            step={0.1}
            disabled={isHistoricalOnly}
            value={jumpIntensity}
            onChange={(e) => setJumpIntensity(Number(e.target.value))}
            onMouseUp={() => onSetSynthetic({ jump_intensity: jumpIntensity })}
            onTouchEnd={() => onSetSynthetic({ jump_intensity: jumpIntensity })}
            onKeyUp={() => onSetSynthetic({ jump_intensity: jumpIntensity })}
          />
        </div>

        <div className="slider-row">
          <div className="control-label-row">
            <label htmlFor="jump-scale-slider">Ampiezza Jump</label>
            <span className="mono-val">{formatFixed(jumpScale, 2, 1)}x</span>
          </div>
          <input
            id="jump-scale-slider"
            type="range"
            min={0.2}
            max={3.0}
            step={0.1}
            disabled={isHistoricalOnly}
            value={jumpScale}
            onChange={(e) => setJumpScale(Number(e.target.value))}
            onMouseUp={() => onSetSynthetic({ jump_scale: jumpScale })}
            onTouchEnd={() => onSetSynthetic({ jump_scale: jumpScale })}
            onKeyUp={() => onSetSynthetic({ jump_scale: jumpScale })}
          />
        </div>

        <div className="slider-row">
          <div className="control-label-row">
            <label htmlFor="spread-scale-slider">Scala Spread</label>
            <span className="mono-val">{formatFixed(spreadScale, 2, 1)}x</span>
          </div>
          <input
            id="spread-scale-slider"
            type="range"
            min={0.5}
            max={4.0}
            step={0.1}
            disabled={isHistoricalOnly}
            value={spreadScale}
            onChange={(e) => setSpreadScale(Number(e.target.value))}
            onMouseUp={() => onSetSynthetic({ spread_scale: spreadScale })}
            onTouchEnd={() => onSetSynthetic({ spread_scale: spreadScale })}
            onKeyUp={() => onSetSynthetic({ spread_scale: spreadScale })}
          />
        </div>
      </div>

      <div className="control-group">
        <h3>Checkpoint &amp; Ripristino Ecosistema</h3>
        <div className="checkpoint-save-row">
          <input
            type="text"
            className="checkpoint-input"
            placeholder="Nome opzionale (es. run_btc_v1)"
            aria-label="Nome del checkpoint"
            value={ckptName}
            maxLength={64}
            onChange={(e) => setCkptName(e.target.value)}
          />
          <button
            type="button"
            className="btn-action"
            disabled={checkpointBusy}
            onClick={() => {
              onSaveCheckpoint(ckptName || undefined);
              setCkptName('');
            }}
          >
            <Save size={14} aria-hidden="true" />
            <span>{checkpointBusy ? '...' : 'Salva'}</span>
          </button>
        </div>

        {checkpointNotice && (
          <p className="checkpoint-notice" role="status">
            {checkpointNotice}
          </p>
        )}

        {checkpoints.length === 0 ? (
          <p className="panel-sub">Nessun checkpoint salvato ancora.</p>
        ) : (
          <ul className="checkpoint-list">
            {checkpoints.slice(0, 5).map((ckpt) => (
              <li key={ckpt.filename} className="checkpoint-item">
                <div className="checkpoint-meta">
                  <strong className="mono-cell">{ckpt.name}</strong>
                  <span>
                    #{ckpt.steps_executed} · {ckpt.symbol} · {ckpt.mature_count} mat · Cryo{' '}
                    {ckpt.cryobank_archived}
                  </span>
                </div>
                <button
                  type="button"
                  className="btn-chip"
                  disabled={checkpointBusy || ckpt.schema_compatible === false}
                  onClick={() => onLoadCheckpoint(ckpt.filename)}
                >
                  <FolderOpen size={12} aria-hidden="true" />
                  <span>Carica</span>
                </button>
              </li>
            ))}
          </ul>
        )}
      </div>
    </section>
  );
}
