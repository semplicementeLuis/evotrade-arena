<div align="center">

# EvoTrade Arena

### Ecosistema Evolutivo di Intelligenza Artificiale per il Trading Algoritmico

*Una palestra digitale in cui 144 bot appartenenti a 6 famiglie di Intelligenza Artificiale competono, si evolvono per selezione naturale e superano rigorosi esami statistici prima di essere esportati per il paper trading.*

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20%7C%20MPS%20%7C%20CUDA-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20%2B%20WebSocket-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React + TypeScript](https://img.shields.io/badge/React%2019-TypeScript%20%2B%20Vite-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://react.dev/)
[![Automated Tests](https://img.shields.io/badge/Test%20Automatici-266-2EA043?style=for-the-badge&logo=pytest&logoColor=white)](#qualità-del-codice-e-test)
[![License: MIT](https://img.shields.io/badge/Licenza-MIT-F59E0B?style=for-the-badge)](LICENSE)

<br />

<img src="docs/assets/dashboard-overview.png" alt="EvoTrade Arena — Dashboard Live con grafico a candele, KPI e controlli interattivi" width="100%" />

*La dashboard web in tempo reale di EvoTrade Arena: grafico live a candele con i segnali del bot leader, indicatori ecologici e pannello di controllo interattivo.*

</div>

---

## Indice

- [Cos'è EvoTrade Arena e perché nasce](#cosè-evotrade-arena-e-perché-nasce)
- [Come funziona, in parole semplici](#come-funziona-in-parole-semplici)
- [Le 6 "Famiglie" di Bot in Competizione](#le-6-famiglie-di-bot-in-competizione)
- [Cosa rende realistica la simulazione](#cosa-rende-realistica-la-simulazione)
- [La Dashboard Interattiva in Tempo Reale](#la-dashboard-interattiva-in-tempo-reale)
- [I 3 Esami di Validazione prima del Paper Trading](#i-3-esami-di-validazione-prima-del-paper-trading)
- [Competenze Tecniche e Stack Utilizzato](#competenze-tecniche-e-stack-utilizzato)
- [Struttura del Progetto](#struttura-del-progetto)
- [Avvio Rapido](#avvio-rapido)
- [Documentazione Avanzata](#documentazione-avanzata)
- [Disclaimer](#disclaimer)

---

## Cos'è EvoTrade Arena e perché nasce

Nel mondo della finanza quantitativa esiste un problema classico: **molti algoritmi sembrano infallibili sui dati del passato, ma falliscono appena incontrano il mercato reale**. Succede perché imparano a memoria gli andamenti storici invece di sviluppare strategie davvero adattive, oppure perché i test ignorano costi, ritardi e momenti di panico del mercato.

**EvoTrade Arena** nasce per affrontare questo limite combinando **algoritmi evolutivi**, **simulazione realistica di mercato** e **validazione statistica rigorosa** in un'unica piattaforma full-stack:

1. **Invece di progettare una singola strategia rigida**, la piattaforma fa competere **144 agenti intelligenti** contemporaneamente in un ecosistema ispirato alla selezione naturale.
2. **Ogni bot parte con un capitale virtuale realistico** (`100 USDT`) e affronta le stesse regole di una vera borsa cripto (commissioni, leva controllata, stop-loss, liquidazioni e slittamenti di prezzo).
3. **Solo le strategie che dimostrano costanza nel tempo** possono riprodursi, trasmettendo i propri "geni" alle generazioni successive e superando poi un **percorso di validazione a 3 stadi** prima di poter operare in modalità simulata (*paper trading*).

---

## Come funziona, in parole semplici

```mermaid
flowchart LR
    A["Dati di Mercato<br/>(Storici + Scenari Simulati)"] --> B["Arena Evolutiva<br/>(144 Bot · 6 Famiglie)"]
    B --> C["Simulatore Realistico<br/>(Costi, Leva, Stop-Loss)"]
    C --> D["Selezione Naturale<br/>& Banca Genetica"]
    D -->|"Nuove generazioni"| B
    D --> E["Esame Finale<br/>a 3 Stadi"]
    E --> F["Bot Esportato<br/>(Pronto per Paper Trading)"]
```

Il ciclo della piattaforma segue cinque fasi continue:

1. **Alimentazione dei mercati**: l'arena alterna dati storici reali (`BTC/USDT`, `ETH/USDT`, `SOL/USDT`) a mercati sintetici generati matematicamente per simulare rialzi, ribassi, fasi laterali e crolli improvvisi.
2. **Decisioni in tempo reale**: minuto dopo minuto, tutti i 144 bot analizzano l'andamento del mercato attraverso indicatori normalizzati (indipendenti dal livello di prezzo) e decidono se comprare, vendere o restare fermi.
3. **Sopravvivenza e selezione**: i bot che gestiscono bene il rischio guadagnano punteggio (*fitness*) e si riproducono; quelli che subiscono perdite eccessive o restano inattivi troppo a lungo vengono sostituiti da nuove generazioni.
4. **Monitoraggio live**: l'intero ecosistema è osservabile e controllabile da browser tramite una dashboard web reattiva aggiornata fino a 15 volte al secondo via WebSocket.
5. **Esame ed esportazione**: quando emergono strategie promettenti, una pipeline automatica le sottopone a 3 livelli di verifica indipendenti ed esporta i finalisti come moduli pronti all'uso.

---

## Le 6 "Famiglie" di Bot in Competizione

Per evitare che l'ecosistema si appiattisca su un solo modo di ragionare, l'arena ospita **6 famiglie architetturalmente diverse** (`24` bot per famiglia all'avvio, con una quota minima garantita del `10%` per preservare la biodiversità):

| Famiglia | Come ragiona, in parole semplici | Punto di forza |
|---|---|---|
| **Linear / Logistic** | Combina gli indicatori di mercato con dei pesi numerici diretti. | Semplicità, rapidità e bassa propensione a "imparare a memoria". |
| **GP Tree** *(Alberi Evolutivi)* | Costruisce formule matematiche ad albero che mutano e si ricombinano nel tempo. | Scopre relazioni non banali restando interpretabile. |
| **Neural NEAT** *(Reti Neurali)* | Mini reti neurali la cui struttura e i cui collegamenti evolvono automaticamente. | Cattura schemi complessi e non lineari nei movimenti di prezzo. |
| **Mixture of Experts** | Un gruppo di piccoli "specialisti" coordinati da un selettore che sceglie chi ascoltare. | Si adatta meglio quando il mercato cambia comportamento. |
| **Rule Specialist** | Insieme di regole esplicite del tipo *"se succede X e Y, allora apri posizione"*. | Massima leggibilità logica delle decisioni prese. |
| **Hybrid Ensemble** | Unisce più approcci diversi in un voto collettivo pesato. | Maggiore stabilità grazie alla diversificazione interna. |

---

## Cosa rende realistica la simulazione

Molti simulatori amatoriali producono risultati irrealistici. EvoTrade Arena integra fin dal nucleo una serie di protezioni progettate per rispecchiare i vincoli reali dei mercati finanziari:

- **Zero "sfera di cristallo" (simulazione strettamente causale)**: nessun bot può mai vedere dati futuri; ogni decisione presa alla chiusura di una candela viene eseguita al più presto all'apertura della candela successiva.
- **Costi e frizioni reali**: commissioni differenziate (*maker* e *taker*), scostamenti di prezzo (*slippage*) proporzionali alla volatilità del momento, *funding rate* periodico, limiti di leva (max `3x`) e regole ufficiali di arrotondamento degli exchange.
- **Gestione rigorosa del rischio**: ordine deterministico degli eventi all'interno della stessa candela (`Liquidazione → Stop-Loss → Take-Profit`), così da non sovrastimare mai i profitti nei momenti di forte volatilità.
- **Soglia di maturità obbligatoria**: un bot appena nato che indovina un paio di operazioni fortunate non può subito salire in cima alla classifica o riprodursi — deve prima sopravvivere per un numero minimo di candele e chiudere almeno 25 operazioni.
- **Cryobank (Banca della Memoria Multi-Regime)**: il sistema salva periodicamente i migliori esemplari per ciascuno scenario di mercato (*rialzo, ribasso, laterale, crollo*). Quando il mercato cambia bruscamente o la mortalità aumenta, l'arena può reintrodurre una piccola quota di "veterani" adatti al nuovo contesto.

---

## La Dashboard Interattiva in Tempo Reale

Oltre a poter girare alla massima velocità senza grafica (*Headless Turbo* su CPU o GPU), la piattaforma integra una **dashboard web completa in React e TypeScript**, servita direttamente dal backend FastAPI sulla stessa porta e accessibile anche da altri dispositivi sulla rete locale.

<div align="center">
  <img src="docs/assets/dashboard-analytics.png" alt="EvoTrade Arena — Curve equity comparative delle 6 razze e classifica bot maturi" width="100%" />
  <br />
  <em>Confronto in tempo reale delle curve di rendimento tra le 6 famiglie evolutive e classifica filtrabile dei bot maturi.</em>
</div>

<br />

Dalla dashboard è possibile:
- **Osservare il grafico live a candele** con i punti di ingresso, uscita, stop-loss e take-profit del bot leader o di qualsiasi bot selezionato.
- **Confrontare le 6 famiglie** sia per rendimento medio sia per miglior rappresentante.
- **Intervenire in diretta sull'ecosistema**: mettere in pausa, variare la velocità fino a `10x`, modificare i tassi di mutazione/incrocio genetico o aumentare volatilità e shock del mercato sintetico per testare la resilienza dei bot.
- **Esplorare la genealogia, il Cryobank e avviare la validazione finale** con un clic direttamente dall'interfaccia.

---

## I 3 Esami di Validazione prima del Paper Trading

Prima che un bot possa essere promosso ed esportato, deve superare una **pipeline di validazione automatica a 3 stadi**, pensata per scartare le strategie semplicemente "fortunate":

1. **Esame 1 — Tenuta su dati mai visti e mercati diversi**  
   Il bot viene testato su finestre temporali future separate da un periodo di "quarantena" (*embargo*) e su altre criptovalute (`ETH/USDT`, `SOL/USDT`) per verificare che abbia imparato dinamiche generali e non i dettagli di un solo grafico.
2. **Esame 2 — Resistenza al caso e agli imprevisti**  
   Le sue performance vengono ricombinate in **1.000 simulazioni statistiche** (*block bootstrap*) e messe alla prova con ordini saltati o eseguiti a prezzi leggermente peggiori.
3. **Esame 3 — Stress test estremo e controllo contro la "fortuna statistica"**  
   Commissioni e slittamenti di prezzo vengono raddoppiati, viene aggiunto un ritardo di esecuzione e viene applicato il *Deflated Sharpe Ratio*, un criterio statistico che penalizza i risultati ottenuti solo perché si sono provati tanti candidati.

I **3–5 migliori finalisti** che superano i test vengono esportati in una cartella autonoma completa di configurazione, genoma, report di validazione e script pronto per il **paper trading** (simulazione locale `dry_run` oppure ambienti demo/testnet di **Binance** e **Bybit**, senza mai mettere a rischio fondi reali).

---

## Competenze Tecniche e Stack Utilizzato

Questo progetto è stato progettato e sviluppato end-to-end con criteri da software di produzione, unendo intelligenza artificiale, ingegneria backend, frontend interattivo e testing automatizzato.

### Numeri in sintesi
- **~20.400 righe** di codice sorgente (Python + TypeScript/React)
- **266 test automatici** (unitari, di integrazione, API/WebSocket e suite end-to-end a 5 livelli)
- **6 architetture AI** valutabili sia singolarmente sia in parallelo su **CPU, Apple Silicon (MPS) e GPU NVIDIA (CUDA)**
- **Architettura single-port** (API REST + WebSocket real-time a `10–15 Hz` + frontend compilato)

### Stack Tecnologico

| Area | Tecnologie & Pratiche |
|---|---|
| **Intelligenza Artificiale & Calcolo** | `Python 3.12`, `PyTorch`, `NumPy`, `Pandas`, `SciPy`, `PyArrow` (Parquet/Feather) |
| **Backend & Dati di Mercato** | `FastAPI`, `Uvicorn`, `WebSockets`, `Pydantic v2`, `CCXT`, configurazioni `YAML` |
| **Frontend & Visualizzazione** | `React 19`, `TypeScript`, `Vite`, `TradingView Lightweight Charts v5`, `Lucide Icons` |
| **Qualità & Ingegneria** | `Pytest` (266 test), `Mypy` (strict typing), `Ruff` (linting), `uv` (lockfile riproducibile) |

---

## Struttura del Progetto

```text
evotrade-arena/
├── configs/                 # 4 preset YAML (standard, turbo GPU, dashboard LAN, stress test)
├── data/fixtures/           # Dataset storici di esempio inclusi per l'avvio immediato offline
├── docs/                    # Guida tecnica approfondita e asset visivi
├── frontend/                # Dashboard web interattiva in React 19 + TypeScript + Vite
├── scripts/                 # Entrypoint pronti per esecuzione, benchmark GPU e validazione
├── src/evotrade/
│   ├── breeds/              # Le 6 famiglie evolutive e gli operatori genetici
│   ├── core/                # Tipi condivisi, configurazione validata e RNG deterministico
│   ├── dashboard/           # Server FastAPI, API REST e telemetria WebSocket real-time
│   ├── data/                # Feed storico CCXT, cache locale e generatore di mercati sintetici
│   ├── ecology/             # Popolazione, metabolismo, maturità e ciclo di simulazione
│   ├── evolution/           # Funzione di fitness, selezione a torneo e Cryobank multi-regime
│   ├── export/              # Esportazione finalisti e connettori per paper trading demo/testnet
│   ├── features/            # Libreria indicatori scale-free con ring-buffer causale
│   ├── sim/                 # Motore di simulazione USDT-M con microstruttura e vincoli reali
│   └── validation/          # Pipeline a 3 stadi (Walk-Forward, Bootstrap, Stress Test & DSR)
└── tests/                   # 266 test automatici (unit, integration, API/WS e 5-tier E2E)
```

---

## Avvio Rapido

Per provare subito la piattaforma in locale (usando i dati di esempio già inclusi, **senza bisogno di API key**):

### Prerequisiti
- **Python 3.12** gestito con [`uv`](https://docs.astral.sh/uv/)
- **Node.js ≥ 20** (per compilare la dashboard web)

### 1. Installa le dipendenze e compila la dashboard

```bash
git clone https://github.com/semplicementeLuis/evotrade-arena.git
cd evotrade-arena

# Dipendenze Python
uv sync

# Compilazione frontend React
cd frontend && npm install && npm run build && cd ..
```

### 2. Avvia la Dashboard Live

```bash
uv run python scripts/run_arena.py \
  --config configs/live_lan.yaml \
  --mode live_stream \
  --host 127.0.0.1 \
  --port 8000 \
  --offline
```

Apri il browser su **`http://127.0.0.1:8000`** per seguire l'arena in tempo reale.

### 3. Modalità veloce da terminale e validazione

```bash
# Evoluzione ad alta velocità senza grafica (rileva automaticamente GPU CUDA / Apple MPS / CPU)
uv run python scripts/run_arena.py --config configs/turbo_gpu.yaml --mode headless_turbo --steps 500 --offline

# Pipeline di validazione a 3 stadi ed esportazione finalisti
uv run python scripts/validate_and_export.py --config configs/default.yaml --output-dir exports/finalists --steps 240 --offline
```

---

## Qualità del Codice e Test

La base di codice è accompagnata da una suite di **266 test automatici** eseguibili completamente offline:

```bash
# Esegui tutta la suite di test
uv run pytest -v

# Controllo stile e tipizzazione statica
uv run ruff check src tests
uv run mypy src
```

---

## Documentazione Avanzata

Per chi desidera approfondire gli aspetti operativi e infrastrutturali (installazione su **Ubuntu Server**, verifica **GPU NVIDIA CUDA**, apertura firewall LAN, modalità sviluppo **Vite HMR**, benchmark VRAM e collegamento a **Binance/Bybit Testnet**), è disponibile la guida dedicata:

➡️ **[Guida Tecnica e Operativa (`docs/GUIDA_TECNICA.md`)](docs/GUIDA_TECNICA.md)**

---

## Disclaimer

> **Nota importante:** EvoTrade Arena è un progetto personale di **ricerca, sperimentazione su algoritmi evolutivi e ingegneria del software**. Non costituisce in alcun modo consulenza finanziaria, sollecitazione all'investimento o garanzia di rendimento. Il trading di strumenti derivati e criptovalute comporta rischi elevati; la piattaforma è progettata esclusivamente per scopi educativi, di simulazione e di *paper trading*.

---

<div align="center">
  Sviluppato da <a href="https://github.com/semplicementeLuis"><b>semplicementeLuis</b></a> · Rilasciato sotto <a href="LICENSE">Licenza MIT</a>
</div>
