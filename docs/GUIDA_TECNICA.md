# EvoTrade Arena — Guida Tecnica e Operativa

Questa guida raccoglie i dettagli tecnici di installazione, configurazione avanzata, esecuzione su GPU/server LAN, validazione statistica a 3 stadi e paper trading standalone.  
Per una presentazione chiara e panoramica del progetto, torna al [README principale](../README.md).

---

## Indice

1. [Requisiti di Sistema e Installazione (Ubuntu Server / macOS / GPU NVIDIA)](#requisiti-di-sistema-e-installazione)
2. [Preset di Configurazione YAML](#preset-di-configurazione-yaml)
3. [Modalità Headless Turbo e Benchmark VRAM](#modalità-headless-turbo-e-benchmark-vram)
4. [Modalità Live Stream su Rete Locale (LAN)](#modalità-live-stream-su-rete-locale-lan)
5. [Modalità Sviluppo Frontend (Vite HMR)](#modalità-sviluppo-frontend-vite-hmr)
6. [Validazione a 3 Stadi ed Esportazione Finalisti](#validazione-a-3-stadi-ed-esportazione-finalisti)
7. [Paper Trading Standalone (`dry_run`, Binance Testnet/Demo, Bybit Demo/Testnet)](#paper-trading-standalone)
8. [Suite di Test Automatici](#suite-di-test-automatici)

---

## Requisiti di Sistema e Installazione

### Prerequisiti
- **Sistema operativo**: Ubuntu Server 22.04 / 24.04 LTS oppure macOS (Apple Silicon / Intel)
- **Python**: `3.12` gestito tramite **`uv`**
- **Node.js & npm**: Node.js `>= 20` e `npm >= 10` per compilare il frontend React/Vite
- **Hardware**:
  - Modalità CPU-only: macchina multi-core x86_64 o ARM64 (Apple MPS supportato automaticamente su Apple Silicon)
  - Modalità GPU: GPU NVIDIA (es. 8GB VRAM o superiore) con driver NVIDIA e runtime CUDA installati

### 1. Dipendenze di sistema su Ubuntu Server

```bash
# 1. Aggiorna i pacchetti di sistema e installa dipendenze base
sudo apt-get update && sudo apt-get install -y curl git build-essential

# 2. Installa uv (gestore pacchetti e ambienti Python)
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"

# 3. Installa Node.js 22 LTS e npm (per la build del frontend React/Vite)
curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash -
sudo apt-get install -y nodejs
```

### 2. Sincronizzazione Dipendenze Python e Verifica GPU

```bash
git clone https://github.com/semplicementeLuis/evotrade-arena.git
cd evotrade-arena

# Crea automaticamente il virtualenv Python 3.12 e installa le dipendenze dal lockfile
uv sync
```

Verifica opzionale della GPU NVIDIA con PyTorch CUDA:

```bash
uv run python -c "import torch; print('CUDA disponibile:', torch.cuda.is_available(), '| Dispositivo:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

### 3. Compilazione del Frontend (`frontend/dist`)

FastAPI serve direttamente i file statici compilati di React + Vite + `lightweight-charts` v5 sulla stessa porta `8000`:

```bash
cd frontend
npm install
npm run build
cd ..
```

Al termine, la directory `frontend/dist/` conterrà `index.html` e `assets/` pronti per la pubblicazione.

---

## Preset di Configurazione YAML

Tutti i parametri di simulazione, feed dati, razze, ecologia, validazione e server sono configurabili nella cartella `configs/`:

| Preset YAML | Modalità Feed | Compute Mode | Utilizzo Principale |
|---|---|---|---|
| `configs/default.yaml` | `hybrid` (storico + sintetico) | `headless_turbo` | Configurazione bilanciata standard (`BTC/USDT`, 144 bot, `100 USDT`, max leva `3x`) |
| `configs/turbo_gpu.yaml` | `hybrid` (ring buffer `4096`) | `headless_turbo` | Esecuzione massima velocità senza UI su CPU o GPU NVIDIA (`--device auto`) |
| `configs/live_lan.yaml` | `hybrid` | `live_stream` | Dashboard LAN FastAPI + WebSocket a `12 Hz` su `0.0.0.0:8000` |
| `configs/synthetic_stress.yaml` | `synthetic_only` | `headless_turbo` | Stress test con volatilità elevata, jump-diffusion frequenti e spread ampliati |

---

## Modalità Headless Turbo e Benchmark VRAM

Per eseguire l'evoluzione alla massima velocità senza interfaccia grafica (su CPU, Apple MPS o GPU NVIDIA):

```bash
# Esegui 500 step in modalità Headless Turbo (auto-rileva CUDA/MPS/CPU)
uv run python scripts/run_arena.py \
  --config configs/turbo_gpu.yaml \
  --mode headless_turbo \
  --steps 500 \
  --device auto
```

Oppure tramite la CLI unificata:

```bash
uv run python -m evotrade.cli run --config configs/turbo_gpu.yaml --mode headless_turbo --steps 500
```

Per misurare throughput (`steps/sec`, `bot_steps/sec`) e consumo di memoria/VRAM:

```bash
uv run python scripts/benchmark_turbo.py \
  --config configs/turbo_gpu.yaml \
  --steps 200 \
  --warmup 30 \
  --device auto
```

---

## Modalità Live Stream su Rete Locale (LAN)

In modalità **Live Stream**, FastAPI espone su una **porta singola (`0.0.0.0:8000`)** sia la UI statica (`/`), sia le API REST (`/api/*`), sia lo stream WebSocket a `10–15 Hz` (`/ws/arena`):

```bash
uv run python scripts/run_arena.py \
  --config configs/live_lan.yaml \
  --mode live_stream \
  --host 0.0.0.0 \
  --port 8000 \
  --ws-hz 12
```

*(Aggiungi `--offline` per avviare immediatamente usando le fixture storiche locali incluse nel repository senza chiamate di rete esterne.)*

### Apertura Firewall su Ubuntu Server (UFW)

Se UFW è attivo sul server, consenti l'accesso sulla porta `8000` dalla rete locale:

```bash
sudo ufw allow 8000/tcp
sudo ufw status
hostname -I
```

Da qualsiasi dispositivo connesso alla stessa rete locale (es. browser su Mac/PC/tablet), apri:

```text
http://<IP-DEL-SERVER>:8000
```

---

## Modalità Sviluppo Frontend (Vite HMR)

Per sviluppare sul frontend con hot-reload istantaneo su porta `5173`:

```bash
# Terminale 1 — Backend API + WebSocket
uv run python scripts/run_arena.py --config configs/live_lan.yaml --mode live_stream --host 127.0.0.1 --port 8000

# Terminale 2 — Vite Dev Server (proxy automatico /api e /ws -> 127.0.0.1:8000)
cd frontend
npm run dev
```

Il file `frontend/vite.config.ts` instrada automaticamente tutte le chiamate `/api/*` e `/ws/*` verso `http://127.0.0.1:8000`.

---

## Validazione a 3 Stadi ed Esportazione Finalisti

La pipeline di validazione verifica ogni candidato attraverso tre stadi sequenziali prima dell'esportazione:
- **Stadio 1**: Walk-Forward Out-of-Sample con purged embargo (`>= 120` candele) e test Cross-Asset (`ETH/USDT`, `SOL/USDT`).
- **Stadio 2**: Stationary Block Bootstrap (`1000` iterazioni) e perturbazioni stocastiche su slippage ed esecuzione ordini.
- **Stadio 3**: Stress Test con slippage `2x`, commissioni maggiorate, `+1` candela di latenza e filtro **Deflated Sharpe Ratio** (`DSR >= 0.95`).

Per avviarla da terminale (offline su fixture + continuazione sintetica) ed esportare i top `3–5` finalisti in `exports/finalists/<bot_id>/`:

```bash
uv run python scripts/validate_and_export.py \
  --config configs/default.yaml \
  --output-dir exports/finalists \
  --steps 240 \
  --offline
```

È possibile avviare la validazione anche direttamente dalla dashboard web nella scheda **"Validazione & Finalisti"** (`POST /api/validation/run` e `GET /api/finalists`).

Ogni bundle esportato in `exports/finalists/<bot_id>/` include:
- `manifest.json` (con verifica `feature_schema_hash`)
- `genome.json` ed eventuale `weights.pt`
- `config.yaml` e `validation_report.json`
- `agent_runner.py` (eseguibile standalone)

---

## Paper Trading Standalone

Ogni finalista esportato utilizza la stessa `FeaturePipeline` dell'Arena (controllando `feature_schema_hash` all'avvio) e supporta tre modalità operative:

### 1. Live Public Dry-Run (Senza API Key)

Utilizza i dati pubblici OHLCV tramite CCXT (o fallback offline locale) simulando gli ordini in locale senza inviare nulla all'exchange:

```bash
uv run python exports/finalists/<bot_id>/agent_runner.py --mode dry_run --steps 60
```

### 2. Binance USDT-M Testnet / Demo

Esporta le chiavi di test tramite variabili d'ambiente (mai nel codice sorgente):

```bash
export EVOTRADE_API_KEY="la_tua_api_key_testnet"
export EVOTRADE_API_SECRET="il_tuo_api_secret_testnet"

# Binance USDT-M Testnet (sandbox)
uv run python exports/finalists/<bot_id>/agent_runner.py --mode binance_testnet --steps 60

# Oppure Binance Demo Trading
uv run python exports/finalists/<bot_id>/agent_runner.py --mode binance_demo --steps 60
```

### 3. Bybit Demo / Testnet

```bash
export EVOTRADE_API_KEY="la_tua_api_key_bybit_demo"
export EVOTRADE_API_SECRET="il_tuo_api_secret_bybit_demo"

# Bybit Demo
uv run python exports/finalists/<bot_id>/agent_runner.py --mode bybit_demo --steps 60

# Oppure Bybit Testnet
uv run python exports/finalists/<bot_id>/agent_runner.py --mode bybit_testnet --steps 60
```

---

## Suite di Test Automatici

Per eseguire l'intera suite di 266 test automatici offline (simulatore, feature, 6 razze, ecologia, validazione, esportazione, dashboard API/WebSocket e suite E2E a 5 livelli):

```bash
uv run pytest -v
```

Per eseguire una sottoparte specifica (es. dashboard e validazione):

```bash
uv run pytest tests/validation_dashboard/ -v
```

Controlli di qualità statica (linting e type-checking):

```bash
uv run ruff check src tests
uv run mypy src
```
