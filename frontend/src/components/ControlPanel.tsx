import { useEffect, useState } from 'react';
import { AlertCircle, FolderOpen, Save, Sliders } from 'lucide-react';
import type {
  CheckpointSummary,
  ControlsState,
  DataMode,
  SyntheticParamsState,
} from '../types/telemetry';
import { formatFixed, safeNum } from '../utils/format';

interface ControlPanelProps {
  controls: ControlsState | undefined;
  syntheticParams: SyntheticParamsState | undefined;
  dataMode: DataMode;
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
  onSaveCheckpoint: (name?: string) => void;
  onLoadCheckpoint: (filename: string) => void;
}

const SPEED_PRESETS = [0.5, 1.0, 2.0, 5.0, 10.0];

export function ControlPanel({
  controls,
  syntheticParams,
  dataMode,
  controlError,
  checkpoints,
  checkpointBusy,
  checkpointNotice,
  onClearError,
  onSetPaused,
  onSetSpeed,
  onSetMutation,
  onSetSynthetic,
  onSaveCheckpoint,
  onLoadCheckpoint,
}: ControlPanelProps) {
  const paused = controls?.paused ?? false;
  const [ckptName, setCkptName] = useState<string>('');
  const [speedDraft, setSpeedDraft] = useState<number>(safeNum(controls?.speed_multiplier, 1.0));
  const [smallMut, setSmallMut] = useState<number>(safeNum(controls?.small_mutation_rate, 0.8));
  const [largeMut, setLargeMut] = useState<number>(safeNum(controls?.large_mutation_rate, 0.12));
  const [crossover, setCrossover] = useState<number>(safeNum(controls?.crossover_rate, 0.65));

  const [volScale, setVolScale] = useState<number>(safeNum(syntheticParams?.volatility_scale, 1.0));
  const [jumpIntensity, setJumpIntensity] = useState<number>(
    safeNum(syntheticParams?.jump_intensity, 1.0),
  );
  const [jumpScale, setJumpScale] = useState<number>(safeNum(syntheticParams?.jump_scale, 1.0));
  const [spreadScale, setSpreadScale] = useState<number>(
    safeNum(syntheticParams?.spread_scale, 1.0),
  );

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
