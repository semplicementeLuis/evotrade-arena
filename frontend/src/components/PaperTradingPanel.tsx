import { useCallback, useEffect, useState } from 'react';
import { Bell, Play, Send, ShieldAlert, Square } from 'lucide-react';
import type {
  AlertStatusResponse,
  FinalistSummary,
  MetaPortfolioManifest,
  PaperTradingStatus,
} from '../types/telemetry';
import { formatFixed, formatPct } from '../utils/format';

interface PaperTradingPanelProps {
  finalists: FinalistSummary[];
  metaPortfolio: MetaPortfolioManifest | null;
  active: boolean;
}

function bundleFolderName(bundleDir: string): string {
  const clean = bundleDir.replace(/\/+$/, '');
  const parts = clean.split('/');
  return parts[parts.length - 1] || clean;
}

export function PaperTradingPanel({ finalists, metaPortfolio, active }: PaperTradingPanelProps) {
  const [paperStatus, setPaperStatus] = useState<PaperTradingStatus | null>(null);
  const [alertStatus, setAlertStatus] = useState<AlertStatusResponse | null>(null);
  const [selectedBundle, setSelectedBundle] = useState<string>('');
  const [mode, setMode] = useState<string>('dry_run');
  const [offlineMode, setOfflineMode] = useState<boolean>(true);
  const [maxDdPct, setMaxDdPct] = useState<number>(15);
  const [maxDailyPct, setMaxDailyPct] = useState<number>(8);
  const [busy, setBusy] = useState<boolean>(false);
  const [feedback, setFeedback] = useState<string | null>(null);

  const [webhookUrl, setWebhookUrl] = useState<string>('');
  const [telegramChatId, setTelegramChatId] = useState<string>('');
  const [alertEnabled, setAlertEnabled] = useState<boolean>(true);
  const [alertFeedback, setAlertFeedback] = useState<string | null>(null);

  const bundleOptions = [
    ...(metaPortfolio
      ? [{ value: '_meta_portfolio', label: `Meta-Portfolio (${metaPortfolio.member_count} finalisti · ${metaPortfolio.weighting})` }]
      : []),
    ...finalists.map((f) => ({
      value: bundleFolderName(f.bundle_dir),
      label: `${f.bot_id} · ${f.breed} (${f.symbol}, DSR ${formatFixed(f.dsr, 2)})`,
    })),
  ];

  useEffect(() => {
    if (!selectedBundle && bundleOptions.length > 0) {
      setSelectedBundle(bundleOptions[0].value);
    }
  }, [bundleOptions, selectedBundle]);

  const refreshPaper = useCallback(async () => {
    try {
      const resp = await fetch('/api/paper/status');
      if (resp.ok) {
        setPaperStatus((await resp.json()) as PaperTradingStatus);
      }
    } catch {
      // ignore transient errors
    }
  }, []);

  const refreshAlerts = useCallback(async () => {
    try {
      const resp = await fetch('/api/alerts/status');
      if (resp.ok) {
        const data = (await resp.json()) as AlertStatusResponse;
        setAlertStatus(data);
        setAlertEnabled(data.config.enabled);
        setTelegramChatId((prev) => prev || data.config.telegram_chat_id);
      }
    } catch {
      // ignore
    }
  }, []);

  useEffect(() => {
    if (!active) return;
    void refreshPaper();
    void refreshAlerts();
    const timer = window.setInterval(() => {
      void refreshPaper();
    }, 1500);
    return () => window.clearInterval(timer);
  }, [active, refreshAlerts, refreshPaper]);

  const handleStart = async () => {
    if (!selectedBundle) {
      setFeedback('Esporta prima almeno un finalista nella tab Validazione & Finalisti.');
      return;
    }
    setBusy(true);
    setFeedback(null);
    try {
      const resp = await fetch('/api/paper/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          bundle_name: selectedBundle,
          mode,
          offline: offlineMode,
          poll_interval_sec: offlineMode ? 0.5 : 5.0,
          max_drawdown_pct: maxDdPct / 100,
          max_daily_loss_pct: maxDailyPct / 100,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        setFeedback(`Errore: ${data.detail ?? resp.status}`);
      } else {
        setPaperStatus(data as PaperTradingStatus);
        setFeedback(`Sessione avviata su ${selectedBundle}`);
      }
    } catch (err) {
      setFeedback(err instanceof Error ? err.message : 'Errore avvio paper trading');
    } finally {
      setBusy(false);
    }
  };

  const handleStop = async () => {
    setBusy(true);
    setFeedback(null);
    try {
      const resp = await fetch('/api/paper/stop', { method: 'POST' });
      if (resp.ok) {
        setPaperStatus((await resp.json()) as PaperTradingStatus);
        setFeedback('Sessione paper trading fermata.');
      }
    } finally {
      setBusy(false);
    }
  };

  const handleSaveAlerts = async () => {
    setAlertFeedback(null);
    const body: Record<string, unknown> = {
      enabled: alertEnabled,
      telegram_chat_id: telegramChatId,
    };
    if (webhookUrl.trim()) {
      body.webhook_url = webhookUrl.trim();
    }
    const resp = await fetch('/api/alerts/config', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const data = await resp.json();
    if (!resp.ok) {
      setAlertFeedback(`Errore: ${data.detail ?? resp.status}`);
    } else {
      setWebhookUrl('');
      setAlertFeedback('Configurazione webhook salvata.');
      await refreshAlerts();
    }
  };

  const handleTestAlert = async () => {
    setAlertFeedback(null);
    const resp = await fetch('/api/alerts/test', { method: 'POST' });
    if (resp.ok) {
      const res = (await resp.json()) as { status: string; error?: string | null };
      setAlertFeedback(
        res.status === 'delivered'
          ? 'Notifica di test consegnata!'
          : res.status === 'recorded_local'
            ? 'Registrata in locale (inserisci un URL webhook per inviarla esternamente).'
            : `Stato invio: ${res.status} ${res.error ?? ''}`,
      );
      await refreshAlerts();
    }
  };

  const isRunning = paperStatus?.status === 'running';

  return (
    <div className="medium-panel-grid">
      <div className="medium-card">
        <div className="validation-header-bar">
          <div>
            <h3>Paper Trading Live &amp; Risk Kill-Switch</h3>
            <p className="panel-sub">
              Esegui un finalista esportato o il Meta-Portfolio in loop live con arresto automatico
              di sicurezza
            </p>
          </div>
          <div className="validation-actions">
            {!isRunning ? (
              <button
                type="button"
                className="btn-action btn-primary"
                disabled={busy || bundleOptions.length === 0}
                onClick={() => void handleStart()}
              >
                <Play size={14} aria-hidden="true" />
                <span>Avvia Paper Live</span>
              </button>
            ) : (
              <button
                type="button"
                className="btn-action btn-warn"
                disabled={busy}
                onClick={() => void handleStop()}
              >
                <Square size={14} aria-hidden="true" />
                <span>Ferma Sessione</span>
              </button>
            )}
          </div>
        </div>

        <div className="paper-form-grid">
          <label className="field-block">
            <span>Strategia / Meta-Portfolio</span>
            <select
              value={selectedBundle}
              onChange={(e) => setSelectedBundle(e.target.value)}
              disabled={isRunning || bundleOptions.length === 0}
            >
              {bundleOptions.length === 0 ? (
                <option value="">Nessun finalista esportato</option>
              ) : (
                bundleOptions.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))
              )}
            </select>
          </label>

          <label className="field-block">
            <span>Modalità Connettore</span>
            <select value={mode} onChange={(e) => setMode(e.target.value)} disabled={isRunning}>
              <option value="dry_run">Dry Run (Locale)</option>
              <option value="binance_testnet">Binance Testnet</option>
              <option value="binance_demo">Binance Demo</option>
              <option value="bybit_demo">Bybit Demo</option>
              <option value="bybit_testnet">Bybit Testnet</option>
            </select>
          </label>

          <label className="field-block">
            <span>Kill-Switch Max DD (%)</span>
            <input
              type="number"
              className="checkpoint-input"
              min={1}
              max={90}
              value={maxDdPct}
              disabled={isRunning}
              onChange={(e) => setMaxDdPct(Number(e.target.value))}
            />
          </label>

          <label className="field-block">
            <span>Kill-Switch Daily Loss (%)</span>
            <input
              type="number"
              className="checkpoint-input"
              min={1}
              max={90}
              value={maxDailyPct}
              disabled={isRunning}
              onChange={(e) => setMaxDailyPct(Number(e.target.value))}
            />
          </label>
        </div>

        <label className="checkbox-inline">
          <input
            type="checkbox"
            checked={offlineMode}
            disabled={isRunning}
            onChange={(e) => setOfflineMode(e.target.checked)}
          />
          <span>Stream simulato offline (fixture locali rapide, nessuna API key richiesta)</span>
        </label>

        {feedback && (
          <p className="checkpoint-notice" role="status">
            {feedback}
          </p>
        )}

        {paperStatus?.status === 'killed' && paperStatus.kill_reason && (
          <div className="alert-banner" role="alert">
            <ShieldAlert size={16} aria-hidden="true" />
            <span>Kill-Switch attivato: {paperStatus.kill_reason}</span>
          </div>
        )}

        {paperStatus && (
          <>
            <div className="inspector-stat-grid">
              <div className="inspector-stat">
                <span className="kpi-label">Stato</span>
                <strong className={`status-tag status-${paperStatus.status === 'killed' ? 'failed' : paperStatus.status === 'running' ? 'running' : 'idle'}`}>
                  {paperStatus.status.toUpperCase()}
                </strong>
              </div>
              <div className="inspector-stat">
                <span className="kpi-label">Equity Live</span>
                <strong className="mono-val">{formatFixed(paperStatus.equity, 2)} USDT</strong>
              </div>
              <div className="inspector-stat">
                <span className="kpi-label">Drawdown</span>
                <strong className="mono-val val-negative">
                  {formatPct(paperStatus.drawdown_pct, 2)}
                </strong>
              </div>
              <div className="inspector-stat">
                <span className="kpi-label">PnL Giornaliero</span>
                <strong
                  className={`mono-val ${paperStatus.daily_pnl_pct >= 0 ? 'val-positive' : 'val-negative'}`}
                >
                  {formatPct(paperStatus.daily_pnl_pct, 2)}
                </strong>
              </div>
              <div className="inspector-stat">
                <span className="kpi-label">Barre / Ordini</span>
                <strong className="mono-val">
                  {paperStatus.bars_processed} / {paperStatus.orders_submitted}
                </strong>
              </div>
            </div>

            {paperStatus.orders_log.length > 0 && (
              <div className="table-wrapper inspector-trades-wrap">
                <table className="arena-table">
                  <thead>
                    <tr>
                      <th scope="col">Evento</th>
                      <th scope="col">Side</th>
                      <th scope="col">Qty</th>
                      <th scope="col">Prezzo</th>
                      <th scope="col">PnL</th>
                    </tr>
                  </thead>
                  <tbody>
                    {paperStatus.orders_log
                      .slice(-20)
                      .reverse()
                      .map((ord, idx) => (
                        <tr key={`${ord.timestamp}-${idx}`}>
                          <th scope="row">{ord.event_type}</th>
                          <td>{ord.side.toUpperCase()}</td>
                          <td className="mono-cell">{formatFixed(ord.qty, 5)}</td>
                          <td className="mono-cell">{formatFixed(ord.price, 2)}</td>
                          <td
                            className={`mono-cell ${ord.realized_pnl >= 0 ? 'val-positive' : 'val-negative'}`}
                          >
                            {formatFixed(ord.realized_pnl, 4)}
                          </td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>
            )}
          </>
        )}
      </div>

      <div className="medium-card">
        <div className="title-with-icon" style={{ marginBottom: '0.5rem' }}>
          <Bell size={16} aria-hidden="true" />
          <h3>Notifiche Webhook (Discord / Telegram / Slack)</h3>
        </div>
        <p className="panel-sub" style={{ marginBottom: '0.75rem' }}>
          Invia alert automatici su nuovi finalisti promossi, attivazione Kill-Switch o regime
          HIGH_VOL_CRASH.
        </p>

        <div className="paper-form-grid">
          <label className="field-block">
            <span>Webhook URL {alertStatus?.config.has_webhook_url ? '(configurato)' : ''}</span>
            <input
              type="url"
              className="checkpoint-input"
              placeholder={
                alertStatus?.config.webhook_url_masked ||
                'https://discord.com/api/webhooks/...'
              }
              value={webhookUrl}
              onChange={(e) => setWebhookUrl(e.target.value)}
            />
          </label>
          <label className="field-block">
            <span>Telegram Chat ID (opzionale)</span>
            <input
              type="text"
              className="checkpoint-input"
              placeholder="-100123456789"
              value={telegramChatId}
              onChange={(e) => setTelegramChatId(e.target.value)}
            />
          </label>
        </div>

        <div className="alert-actions-row">
          <label className="checkbox-inline">
            <input
              type="checkbox"
              checked={alertEnabled}
              onChange={(e) => setAlertEnabled(e.target.checked)}
            />
            <span>Notifiche abilitate</span>
          </label>

          <div className="validation-actions">
            <button type="button" className="btn-chip" onClick={() => void handleSaveAlerts()}>
              Salva Webhook
            </button>
            <button type="button" className="btn-chip" onClick={() => void handleTestAlert()}>
              <Send size={13} aria-hidden="true" />
              <span>Invia Test</span>
            </button>
          </div>
        </div>

        {alertFeedback && (
          <p className="checkpoint-notice" role="status">
            {alertFeedback}
          </p>
        )}

        {alertStatus && alertStatus.history.length > 0 && (
          <ul className="checkpoint-list">
            {alertStatus.history
              .slice(-6)
              .reverse()
              .map((h, i) => (
                <li key={`${h.timestamp}-${i}`} className="checkpoint-item">
                  <div className="checkpoint-meta">
                    <strong>
                      [{h.event}] {h.title}
                    </strong>
                    <span>{h.message}</span>
                  </div>
                  <span className="pill-sm pill-mature">{h.status}</span>
                </li>
              ))}
          </ul>
        )}
      </div>
    </div>
  );
}
