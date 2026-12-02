export type RegimeTag = 'bull_trend' | 'bear_trend' | 'sideways' | 'high_vol_crash';

export type BreedType =
  | 'linear_logistic'
  | 'gp_tree'
  | 'neural_neat'
  | 'mixture_of_experts'
  | 'rule_specialist'
  | 'hybrid_ensemble';

export type DataMode = 'hybrid' | 'historical_only' | 'synthetic_only';

export interface CandleBar {
  ts_ms: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  spread_bps: number;
  funding_rate: number;
}

export interface VitalStats {
  births_total: number;
  deaths_total: number;
  recent_births: number;
  recent_deaths: number;
  birth_rate: number;
  mortality_rate: number;
  death_counts_by_reason: Record<string, number>;
  mature_count: number;
  mean_equity: number;
  max_equity: number;
}

export interface BotSummary {
  slot_idx: number;
  bot_id: string;
  breed: BreedType | string;
  genome_hash: string;
  fitness: number;
  equity: number;
  wallet_balance: number;
  peak_equity: number;
  closed_trades: number;
  total_trades: number;
  age_candles: number;
  generation: number;
  parent_ids: string[];
  mature: boolean;
  position_side: number;
}

export interface EquityCurvePoint {
  step_idx: number;
  ts_ms: number;
  mean_equity: Record<string, number>;
  best_equity: Record<string, number>;
}

export interface GenealogyEvent {
  event_type: string;
  step_idx: number;
  ts_ms: number;
  bot_id: string;
  breed: string;
  parent_ids: string[];
  generation: number;
  reason: string;
  final_equity: number;
  fitness: number;
}

export interface CryobankEntrySummary {
  bot_id: string;
  breed: string;
  fitness: number;
  generation: number;
  genome_hash: string;
}

export interface CryobankSummary {
  total_archived: number;
  capacity_per_regime: number;
  reinjection_pct: number;
  cooldown_candles: number;
  last_reinjection_step: number | null;
  reinjections_total: number;
  last_reinjection_reason: string | null;
  counts_by_regime: Record<string, number>;
  top_by_regime: Record<string, CryobankEntrySummary[]>;
}

export interface TradeEvent {
  step_idx: number;
  ts_ms: number;
  bot_id: string;
  symbol?: string;
  event_type: string;
  side: number;
  qty: number;
  price: number;
  realized_pnl: number;
  return_pct: number;
}

export interface ControlsState {
  paused: boolean;
  speed_multiplier: number;
  small_mutation_rate: number;
  large_mutation_rate: number;
  crossover_rate: number;
}

export interface SyntheticParamsState {
  regime_bias: Record<string, number>;
  volatility_scale: number;
  jump_intensity: number;
  jump_scale: number;
  spread_scale: number;
  persistence_alpha: number;
  offdiag_alpha: number;
  garch_alpha_scale: number;
  garch_beta_scale: number;
  diurnal_amplitude: number;
  base_price: number | null;
  base_volume: number;
  base_spread_bps: number;
}

export interface ArenaTelemetry {
  step_idx: number;
  steps_executed: number;
  ts_ms: number;
  symbol: string;
  curriculum_symbols?: string[];
  asset_switches_total?: number;
  regime: RegimeTag | string;
  candle: CandleBar | null;
  recent_candles?: CandleBar[];
  data_mode?: DataMode;
  schema_hash?: string;
  exhausted?: boolean;
  population_size: number;
  breed_counts: Record<string, number>;
  births_total: number;
  deaths_total: number;
  birth_rate: number;
  mortality_rate: number;
  step_deaths: number;
  step_natural_deaths: number;
  step_displacements: number;
  step_respawns: number;
  step_cryobank_injected: number;
  vital_stats: VitalStats;
  leaderboard: BotSummary[];
  bots: BotSummary[];
  equity_curves: EquityCurvePoint[];
  indicator_usage: Record<string, number>;
  genealogy: GenealogyEvent[];
  cryobank: CryobankSummary;
  recent_trades: TradeEvent[];
  controls: ControlsState;
  synthetic_params?: SyntheticParamsState;
  round_status?: RoundStatus;
}

export interface RoundEstimate {
  timeframe: string;
  bar_interval_ms: number;
  period_days: number;
  bars_per_round: number;
  steps_per_sec: number;
  estimated_seconds: number;
  estimated_human: string;
  turbo: boolean;
  warnings: string[];
}

export interface SymbolAvailability {
  bars: number;
  days: number;
  first_date: string;
  last_date: string;
  source: string;
  train_bars: number;
  oos_holdout_bars: number;
}

export interface RoundHistoryRecord {
  round_number: number;
  symbol: string;
  timeframe: string;
  window_start: string;
  window_end: string;
  effective_days: number;
  bars_executed: number;
  dominant_regime: string;
  survivors_count: number;
  eliminated_count: number;
  population_size: number;
  mean_equity: number;
  max_equity: number;
  best_bot_id: string;
  best_breed: string;
  best_fitness: number;
  duration_sec: number;
  data_source: string;
}

export interface BotCareerSummary {
  bot_id: string;
  breed: string;
  genome_hash: string;
  rounds_played: number;
  rounds_survived: number;
  avg_fitness: number;
  best_equity: number;
  last_equity: number;
  last_round: number;
}

export interface RoundStatus {
  enabled: boolean;
  round_number: number;
  symbol: string;
  timeframe: string;
  bar_interval_ms: number;
  period_days: number;
  effective_days: number;
  window_start: string;
  window_end: string;
  data_source: string;
  bars_done: number;
  bars_total: number;
  progress_pct: number;
  alive_count: number;
  eliminated_count: number;
  population_size: number;
  eta_seconds: number;
  turbo_round: boolean;
  infinite_rounds: boolean;
  symbols: string[];
  holdout_oos_days: number;
  elite_pct: number;
  explorer_pct: number;
  estimate?: RoundEstimate;
  availability: Record<string, SymbolAvailability>;
  history: RoundHistoryRecord[];
  top_careers: BotCareerSummary[];
}

export interface RoundsConfigurePayload {
  enabled?: boolean;
  timeframe?: string;
  period_days?: number;
  symbols?: string[];
  holdout_oos_days?: number;
  warmup_bars?: number;
  elite_pct?: number;
  explorer_pct?: number;
  turbo_round?: boolean;
  infinite_rounds?: boolean;
  restart_now?: boolean;
}

export interface WsFrame {
  type: 'snapshot' | 'delta';
  seq: number;
  payload: Partial<ArenaTelemetry>;
}

export interface HealthResponse {
  status: 'ok';
  paused: boolean;
  speed_multiplier: number;
  compute_mode: 'headless_turbo' | 'live_stream';
  device: string;
  symbol: string;
  curriculum_symbols?: string[];
  asset_switches_total?: number;
  data_mode: DataMode;
  ws_hz: number;
  ws_clients: number;
  steps_executed: number;
  step_idx: number;
  schema_hash: string;
  exhausted: boolean;
  measured_steps_per_sec?: number;
  rounds_enabled?: boolean;
  controls: ControlsState;
  synthetic_params: SyntheticParamsState;
}

export interface ValidationReportSummary {
  bot_id: string;
  breed: string;
  passed: boolean;
  dsr: number;
  failed_checks: string[];
}

export interface ValidationRunSummary {
  schema_hash: string;
  candidates_evaluated: number;
  candidates_passed: number;
  exported_count: number;
  exported_bundles: string[];
  reports: ValidationReportSummary[];
}

export interface ValidationStatusResponse {
  status: 'idle' | 'running' | 'completed' | 'failed';
  started_at: number | null;
  finished_at: number | null;
  error: string | null;
  summary: ValidationRunSummary | null;
}

export interface FinalistSummary {
  bot_id: string;
  breed: string;
  symbol: string;
  feature_schema_hash: string;
  validation_passed: boolean;
  dsr: number;
  bundle_dir: string;
  validation_report: Record<string, unknown>;
}

export interface CheckpointSummary {
  name: string;
  filename: string;
  path: string;
  created_at: string;
  size_bytes: number;
  feature_schema_hash: string;
  schema_compatible?: boolean;
  steps_executed: number;
  symbol: string;
  curriculum_symbols?: string[];
  population_size: number;
  mature_count: number;
  mean_equity: number;
  max_equity: number;
  births_total: number;
  deaths_total: number;
  cryobank_archived: number;
}

export interface FitnessBreakdown {
  score: number;
  sortino: number;
  calmar: number;
  profit_factor: number;
  max_drawdown: number;
  lcb_factor: number;
  shrinkage: number;
  bloat_penalty: number;
  closed_trades: number;
}

export interface BotTradeStats {
  closed_trades: number;
  window_trades: number;
  win_count: number;
  loss_count: number;
  win_rate: number;
  avg_return_pct: number;
  best_return_pct: number;
  worst_return_pct: number;
  realized_pnl_recent: number;
}

export interface GenomeTopFeature {
  name: string;
  lag: number;
  weight: number;
  importance: number;
  role: string;
}

export interface GenomeExpression {
  label: string;
  formula: string;
}

export interface GenomeExplanation {
  breed: string;
  summary: string;
  timing: {
    cooldown_candles: number;
    min_hold_candles: number;
    max_hold_candles: number;
  };
  architecture_stats: Record<string, unknown>;
  top_features: GenomeTopFeature[];
  expressions: GenomeExpression[];
}

export interface BotDetailResponse {
  bot_id: string;
  slot_idx: number;
  breed: string;
  genome_hash: string;
  generation: number;
  parent_ids: string[];
  birth_step: number;
  age_candles: number;
  mature: boolean;
  symbol: string;
  account: {
    equity: number;
    wallet_balance: number;
    peak_equity: number;
    unrealized_pnl: number;
    position_side: number;
    position_qty: number;
    entry_price: number;
    sl_price: number | null;
    tp_price: number | null;
    liq_price: number | null;
    hold_candles: number;
    cooldown_remaining: number;
    inactive_candles: number;
    total_trades: number;
    closed_trades: number;
  };
  fitness_breakdown: FitnessBreakdown;
  trade_stats: BotTradeStats;
  equity_history: number[];
  recent_trades: TradeEvent[];
  explanation: GenomeExplanation;
}

export interface MetaPortfolioMember {
  bot_id: string;
  breed: string;
  symbol: string;
  dsr: number;
  validation_passed: boolean;
  weight: number;
  bundle_dir: string;
}

export interface MetaPortfolioManifest {
  name: string;
  created_at: string;
  feature_schema_hash: string;
  weighting: 'risk_parity' | 'dsr' | 'equal';
  min_consensus: number;
  symbol: string;
  member_count: number;
  members: MetaPortfolioMember[];
  bundle_dir: string;
}

export interface ExperimentRun {
  run_id: string;
  created_at: string;
  name: string;
  mode: string;
  symbol: string;
  curriculum_symbols: string[];
  device: string;
  seed: number;
  steps_executed: number;
  population_size: number;
  mature_count: number;
  mean_equity: number;
  max_equity: number;
  births_total: number;
  deaths_total: number;
  cryobank_archived: number;
  validation_passed: number;
  best_dsr: number;
  tags: string[];
  notes: string;
  config: Record<string, unknown>;
}

export interface ExperimentCompareResponse {
  runs: ExperimentRun[];
  config_diffs: Array<{
    param: string;
    values: Record<string, unknown>;
  }>;
}

export interface PaperOrderLogEntry {
  timestamp: string;
  step_idx?: number;
  event_type: string;
  side: string;
  qty: number;
  price: number;
  realized_pnl: number;
  return_pct?: number;
}

export interface PaperTradingStatus {
  status: 'idle' | 'running' | 'stopped' | 'killed' | 'error';
  target_name: string | null;
  mode: string;
  symbol: string;
  offline: boolean;
  poll_interval_sec: number;
  started_at: string | null;
  stopped_at: string | null;
  kill_reason: string | null;
  last_error: string | null;
  bars_processed: number;
  orders_submitted: number;
  initial_capital: number;
  equity: number;
  wallet_balance: number;
  peak_equity: number;
  drawdown_pct: number;
  daily_pnl_pct: number;
  position_side: number;
  position_qty: number;
  entry_price: number;
  last_price: number;
  kill_switch: {
    max_drawdown_pct: number;
    max_daily_loss_pct: number;
    max_consecutive_errors: number;
  };
  orders_log: PaperOrderLogEntry[];
}

export interface AlertHistoryEntry {
  timestamp: string;
  event: string;
  title: string;
  message: string;
  status: string;
  http_status: number | null;
  error: string | null;
}

export interface AlertStatusResponse {
  config: {
    enabled: boolean;
    has_webhook_url: boolean;
    webhook_url_masked: string;
    telegram_chat_id: string;
    notify_on_validation: boolean;
    notify_on_kill_switch: boolean;
    notify_on_crash_regime: boolean;
  };
  history: AlertHistoryEntry[];
}
