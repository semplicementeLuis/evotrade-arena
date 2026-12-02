import { useCallback, useEffect, useRef, useState } from 'react';
import type {
  ArenaTelemetry,
  BotDetailResponse,
  CandleBar,
  CheckpointSummary,
  ControlsState,
  FinalistSummary,
  HealthResponse,
  MetaPortfolioManifest,
  RoundStatus,
  RoundsConfigurePayload,
  SyntheticParamsState,
  ValidationStatusResponse,
  WsFrame,
} from '../types/telemetry';

export type WsStatus = 'connecting' | 'live' | 'reconnecting' | 'error';

const MAX_CANDLE_HISTORY = 600;

function isValidCandle(c: CandleBar | null | undefined): c is CandleBar {
  return Boolean(
    c &&
      Number.isFinite(c.ts_ms) &&
      c.ts_ms > 0 &&
      Number.isFinite(c.open) &&
      Number.isFinite(c.high) &&
      Number.isFinite(c.low) &&
      Number.isFinite(c.close),
  );
}

function mergeCandles(existing: CandleBar[], incoming: CandleBar[]): CandleBar[] {
  const byTs = new Map<number, CandleBar>();
  for (const c of existing) {
    if (isValidCandle(c)) {
      byTs.set(Math.floor(c.ts_ms / 1000), c);
    }
  }
  for (const c of incoming) {
    if (isValidCandle(c)) {
      byTs.set(Math.floor(c.ts_ms / 1000), c);
    }
  }
  const sorted = Array.from(byTs.entries())
    .sort((a, b) => a[0] - b[0])
    .map(([, bar]) => bar);
  if (sorted.length > MAX_CANDLE_HISTORY) {
    return sorted.slice(sorted.length - MAX_CANDLE_HISTORY);
  }
  return sorted;
}

async function postJson<T>(url: string, body: Record<string, unknown>): Promise<T> {
  const resp = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    try {
      const errBody = (await resp.json()) as { detail?: unknown };
      if (typeof errBody.detail === 'string') {
        detail = errBody.detail;
      } else if (Array.isArray(errBody.detail) && errBody.detail.length > 0) {
        detail = JSON.stringify(errBody.detail);
      }
    } catch {
      // keep default HTTP status message
    }
    throw new Error(detail);
  }
  return (await resp.json()) as T;
}

export function useArenaStream() {
  const [telemetry, setTelemetry] = useState<ArenaTelemetry | null>(null);
  const [candles, setCandles] = useState<CandleBar[]>([]);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [wsStatus, setWsStatus] = useState<WsStatus>('connecting');
  const [finalists, setFinalists] = useState<FinalistSummary[]>([]);
  const [metaPortfolio, setMetaPortfolio] = useState<MetaPortfolioManifest | null>(null);
  const [checkpoints, setCheckpoints] = useState<CheckpointSummary[]>([]);
  const [checkpointBusy, setCheckpointBusy] = useState<boolean>(false);
  const [checkpointNotice, setCheckpointNotice] = useState<string | null>(null);
  const [roundsBusy, setRoundsBusy] = useState<boolean>(false);
  const [validationStatus, setValidationStatus] = useState<ValidationStatusResponse>({
    status: 'idle',
    started_at: null,
    finished_at: null,
    error: null,
    summary: null,
  });
  const [controlError, setControlError] = useState<string | null>(null);

  const lastSeqRef = useRef<number>(0);

  const refreshHealth = useCallback(async () => {
    try {
      const resp = await fetch('/api/health');
      if (resp.ok) {
        const data = (await resp.json()) as HealthResponse;
        setHealth(data);
      }
    } catch {
      // ignore transient network errors
    }
  }, []);

  const refreshFinalists = useCallback(async () => {
    try {
      const [finResp, metaResp] = await Promise.all([
        fetch('/api/finalists'),
        fetch('/api/finalists/meta-portfolio'),
      ]);
      if (finResp.ok) {
        const data = (await finResp.json()) as FinalistSummary[];
        setFinalists(data);
      }
      if (metaResp.ok) {
        const mdata = (await metaResp.json()) as {
          exists: boolean;
          meta_portfolio: MetaPortfolioManifest | null;
        };
        setMetaPortfolio(mdata.meta_portfolio ?? null);
      }
    } catch {
      // ignore
    }
  }, []);

  const refreshCheckpoints = useCallback(async () => {
    try {
      const resp = await fetch('/api/checkpoints');
      if (resp.ok) {
        const data = (await resp.json()) as CheckpointSummary[];
        setCheckpoints(data);
      }
    } catch {
      // ignore
    }
  }, []);

  const refreshValidationStatus = useCallback(async () => {
    try {
      const resp = await fetch('/api/validation/status');
      if (resp.ok) {
        const data = (await resp.json()) as ValidationStatusResponse;
        setValidationStatus(data);
        if (data.status === 'completed') {
          void refreshFinalists();
        }
      }
    } catch {
      // ignore
    }
  }, [refreshFinalists]);

  const applyFramePayload = useCallback(
    (frameType: 'snapshot' | 'delta', payload: Partial<ArenaTelemetry>) => {
      if (!payload || Object.keys(payload).length === 0) {
        return;
      }

      setTelemetry((prev) => {
        if (frameType === 'snapshot' || prev === null) {
          return payload as ArenaTelemetry;
        }
        return { ...prev, ...payload };
      });

      if (Array.isArray(payload.recent_candles)) {
        const incoming = payload.candle
          ? [...payload.recent_candles, payload.candle]
          : payload.recent_candles;
        setCandles(mergeCandles([], incoming));
      } else if (payload.candle) {
        setCandles((prev) => mergeCandles(prev, [payload.candle as CandleBar]));
      }
    },
    [],
  );

  useEffect(() => {
    let cancelled = false;
    let ws: WebSocket | null = null;
    let reconnectTimer: number | null = null;
    let attempt = 0;

    const hydrateRest = async () => {
      try {
        const [stateResp] = await Promise.all([
          fetch('/api/state'),
          refreshHealth(),
          refreshFinalists(),
          refreshCheckpoints(),
          refreshValidationStatus(),
        ]);
        if (!cancelled && stateResp.ok) {
          const stateData = (await stateResp.json()) as ArenaTelemetry;
          applyFramePayload('snapshot', stateData);
        }
      } catch {
        // WS will retry
      }
    };

    const connectWs = () => {
      if (cancelled) return;
      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      const wsUrl = `${proto}//${window.location.host}/ws/arena`;
      setWsStatus(attempt === 0 ? 'connecting' : 'reconnecting');

      ws = new WebSocket(wsUrl);
      ws.onopen = () => {
        if (cancelled) return;
        attempt = 0;
        setWsStatus('live');
      };

      ws.onmessage = (event) => {
        if (cancelled) return;
        try {
          const frame = JSON.parse(String(event.data)) as WsFrame;
          if (typeof frame.seq === 'number') {
            lastSeqRef.current = frame.seq;
          }
          if (frame.type === 'snapshot' || frame.type === 'delta') {
            applyFramePayload(frame.type, frame.payload ?? {});
          }
        } catch {
          // ignore malformed frames
        }
      };

      ws.onerror = () => {
        if (!cancelled) {
          setWsStatus('error');
        }
      };

      ws.onclose = () => {
        if (cancelled) return;
        setWsStatus('reconnecting');
        const delayMs = Math.min(5000, 400 * Math.pow(1.5, Math.min(attempt, 6)));
        attempt += 1;
        reconnectTimer = window.setTimeout(connectWs, delayMs);
      };
    };

    void hydrateRest();
    connectWs();

    const healthTimer = window.setInterval(() => {
      void refreshHealth();
    }, 3000);

    return () => {
      cancelled = true;
      window.clearInterval(healthTimer);
      if (reconnectTimer !== null) {
        window.clearTimeout(reconnectTimer);
      }
      if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
        ws.close();
      }
    };
  }, [
    applyFramePayload,
    refreshCheckpoints,
    refreshFinalists,
    refreshHealth,
    refreshValidationStatus,
  ]);

  useEffect(() => {
    if (validationStatus.status !== 'running') {
      return;
    }
    const timer = window.setInterval(() => {
      void refreshValidationStatus();
    }, 1500);
    return () => window.clearInterval(timer);
  }, [validationStatus.status, refreshValidationStatus]);

  const setPaused = useCallback(
    async (paused: boolean) => {
      setControlError(null);
      try {
        const res = await postJson<{ controls: ControlsState }>('/api/control/pause', { paused });
        setTelemetry((prev) => (prev ? { ...prev, controls: res.controls } : prev));
        await refreshHealth();
      } catch (err) {
        setControlError(err instanceof Error ? err.message : 'Failed to update pause state');
      }
    },
    [refreshHealth],
  );

  const setSpeed = useCallback(
    async (speedMultiplier: number) => {
      setControlError(null);
      try {
        const res = await postJson<{ controls: ControlsState }>('/api/control/speed', {
          speed_multiplier: speedMultiplier,
        });
        setTelemetry((prev) => (prev ? { ...prev, controls: res.controls } : prev));
        await refreshHealth();
      } catch (err) {
        setControlError(err instanceof Error ? err.message : 'Failed to update speed');
      }
    },
    [refreshHealth],
  );

  const setMutationRates = useCallback(
    async (rates: {
      small_mutation_rate?: number;
      large_mutation_rate?: number;
      crossover_rate?: number;
    }) => {
      setControlError(null);
      try {
        const res = await postJson<{ controls: ControlsState }>('/api/control/mutation', rates);
        setTelemetry((prev) => (prev ? { ...prev, controls: res.controls } : prev));
        await refreshHealth();
      } catch (err) {
        setControlError(err instanceof Error ? err.message : 'Failed to update mutation rates');
      }
    },
    [refreshHealth],
  );

  const setSyntheticParams = useCallback(
    async (params: Partial<SyntheticParamsState>) => {
      setControlError(null);
      try {
        const res = await postJson<{ synthetic_params: SyntheticParamsState }>(
          '/api/control/synthetic',
          params as Record<string, unknown>,
        );
        setTelemetry((prev) =>
          prev ? { ...prev, synthetic_params: res.synthetic_params } : prev,
        );
        await refreshHealth();
      } catch (err) {
        setControlError(
          err instanceof Error ? err.message : 'Failed to update synthetic parameters',
        );
      }
    },
    [refreshHealth],
  );

  const triggerValidation = useCallback(
    async (opts?: { candidate_limit?: number; validation_bars?: number; bot_id?: string }) => {
      setControlError(null);
      try {
        const body: Record<string, unknown> = {
          candidate_limit: opts?.candidate_limit ?? 6,
          validation_bars: opts?.validation_bars ?? 2400,
        };
        if (opts?.bot_id) {
          body.bot_id = opts.bot_id;
        }
        const status = await postJson<ValidationStatusResponse>('/api/validation/run', body);
        setValidationStatus(status);
      } catch (err) {
        setControlError(err instanceof Error ? err.message : 'Failed to start validation');
      }
    },
    [],
  );

  const saveCheckpoint = useCallback(
    async (name?: string) => {
      setControlError(null);
      setCheckpointNotice(null);
      setCheckpointBusy(true);
      try {
        const body: Record<string, unknown> = {};
        if (name && name.trim()) {
          body.name = name.trim();
        }
        const res = await postJson<{ checkpoint: CheckpointSummary }>('/api/checkpoints/save', body);
        setCheckpointNotice(`Checkpoint salvato: ${res.checkpoint.filename}`);
        await refreshCheckpoints();
      } catch (err) {
        setControlError(err instanceof Error ? err.message : 'Errore salvataggio checkpoint');
      } finally {
        setCheckpointBusy(false);
      }
    },
    [refreshCheckpoints],
  );

  const loadCheckpoint = useCallback(
    async (filename: string) => {
      setControlError(null);
      setCheckpointNotice(null);
      setCheckpointBusy(true);
      try {
        const res = await postJson<{ checkpoint: CheckpointSummary }>('/api/checkpoints/load', {
          filename,
        });
        setCheckpointNotice(
          `Ripristinato ${res.checkpoint.name} (step #${res.checkpoint.steps_executed})`,
        );
        const stateResp = await fetch('/api/state');
        if (stateResp.ok) {
          const stateData = (await stateResp.json()) as ArenaTelemetry;
          applyFramePayload('snapshot', stateData);
        }
        await Promise.all([refreshHealth(), refreshCheckpoints()]);
      } catch (err) {
        setControlError(err instanceof Error ? err.message : 'Errore ripristino checkpoint');
      } finally {
        setCheckpointBusy(false);
      }
    },
    [applyFramePayload, refreshCheckpoints, refreshHealth],
  );

  const buildMetaPortfolio = useCallback(
    async (weighting: 'risk_parity' | 'dsr' | 'equal' = 'risk_parity') => {
      setControlError(null);
      try {
        const res = await postJson<{ meta_portfolio: MetaPortfolioManifest }>(
          '/api/finalists/meta-portfolio',
          { weighting },
        );
        setMetaPortfolio(res.meta_portfolio);
      } catch (err) {
        setControlError(err instanceof Error ? err.message : 'Errore creazione Meta-Portfolio');
      }
    },
    [],
  );

  const configureRounds = useCallback(
    async (payload: RoundsConfigurePayload) => {
      setControlError(null);
      setRoundsBusy(true);
      try {
        const status = await postJson<RoundStatus>(
          '/api/rounds/configure',
          payload as unknown as Record<string, unknown>,
        );
        setTelemetry((prev) => (prev ? { ...prev, round_status: status } : prev));
        const stateResp = await fetch('/api/state');
        if (stateResp.ok) {
          const stateData = (await stateResp.json()) as ArenaTelemetry;
          applyFramePayload('snapshot', stateData);
        }
        await refreshHealth();
      } catch (err) {
        setControlError(err instanceof Error ? err.message : 'Errore configurazione Round');
      } finally {
        setRoundsBusy(false);
      }
    },
    [applyFramePayload, refreshHealth],
  );

  const completeRoundTurbo = useCallback(async () => {
    setControlError(null);
    setRoundsBusy(true);
    try {
      const status = await postJson<RoundStatus>('/api/rounds/complete-turbo', {});
      setTelemetry((prev) => (prev ? { ...prev, round_status: status } : prev));
      const stateResp = await fetch('/api/state');
      if (stateResp.ok) {
        const stateData = (await stateResp.json()) as ArenaTelemetry;
        applyFramePayload('snapshot', stateData);
      }
      await refreshHealth();
    } catch (err) {
      setControlError(err instanceof Error ? err.message : 'Errore completamento Turbo Round');
    } finally {
      setRoundsBusy(false);
    }
  }, [applyFramePayload, refreshHealth]);

  const fetchBotDetail = useCallback(async (botId: string): Promise<BotDetailResponse | null> => {
    try {
      const resp = await fetch(`/api/bots/${encodeURIComponent(botId)}`);
      if (!resp.ok) return null;
      return (await resp.json()) as BotDetailResponse;
    } catch {
      return null;
    }
  }, []);

  return {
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
    clearControlError: () => setControlError(null),
    setPaused,
    setSpeed,
    setMutationRates,
    setSyntheticParams,
    configureRounds,
    completeRoundTurbo,
    triggerValidation,
    refreshFinalists,
    buildMetaPortfolio,
    refreshCheckpoints,
    saveCheckpoint,
    loadCheckpoint,
    fetchBotDetail,
  };
}
