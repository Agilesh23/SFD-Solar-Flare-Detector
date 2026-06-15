# SFD v2 - Solar Flare Detector

An end-to-end automated space weather processing pipeline designed to ingest, align, nowcast, and forecast solar flares using dual-instrument telemetry from ISRO's Aditya-L1 satellite:
* **SoLEXS** (Solar Low Energy X-ray Spectrometer) - Soft X-rays (SXR, 1-30 keV) measuring thermal plasma parameters.
* **HEL1OS** (High Energy L1 Orbiting X-ray Spectrometer) - Hard X-rays (HXR, 30-150 keV) capturing non-thermal impulsive electron acceleration.

The pipeline comprises a high-cadence 1 Hz ingestion daemon, a SQLite storage backend with Write-Ahead Logging (WAL), an ensemble ML forecasting model, a real-time nowcasting engine, and a FastAPI Gateway with a WebSocket-based live dashboard.

---

## 1. Directory Structure & Architecture

```text
SFD/
├── config.json                       # Central pipeline configuration parameters
├── context.md                        # Context and domain background
├── README.md                         # This file
├── mlops/
│   ├── feature_store/
│   │   └── definitions.py            # Feature engineering schema definitions
│   └── monitoring/
│       └── drift_detector.py         # Kolmogorov-Smirnov statistical drift monitoring
├── models/
│   └── latest/
│       └── metadata.json             # Registered forecasting model metadata & performance metrics
├── src/
│   ├── config.py                     # Configuration loader
│   ├── logging_config.py             # JSON structured log formatter
│   ├── pipeline_daemon.py            # 1 Hz ingestion daemon (simulation, alignment, & push)
│   ├── alerting/
│   │   └── router.py                 # Outbound webhook alert routing
│   ├── dashboard/
│   │   ├── server.py                 # FastAPI API/WebSocket server
│   │   └── static/                   # Frontend assets (index.html, style.css, app.js)
│   ├── forecasting/
│   │   ├── features.py               # 12-channel rolling feature engineering pipeline
│   │   └── model.py                  # PyTorch LSTM + XGBoost/RF ensemble training & evaluation
│   ├── ingestion/
│   │   ├── contracts.py              # Ingestion data validation models
│   │   ├── fits_parser.py            # Telemetry parser
│   │   ├── interfaces.py             # Telemetry reader interfaces
│   │   └── simulator.py              # Real-time Aditya-L1 solar flare simulation engine
│   ├── nowcasting/
│   │   └── detector.py               # Decoupled SXR/HXR nowcast and catalogue merging
│   ├── preprocessing/
│   │   ├── aligner.py                # Telemetry temporal alignment and resampling
│   │   ├── physics.py                # Bremsstrahlung temperature & GOES flux solver
│   │   └── processor.py              # Dead-time correction, despiking, and quiet-Sun estimation
│   └── storage/
│       └── db.py                     # SQLite interface with WAL concurrency
└── tests/
    ├── test_forecasting.py           # ML forecasting tests (features, rotation-binning)
    ├── test_nowcasting.py             # Flare classification & catalogue merger tests
    ├── test_observability.py          # Structured logging & Prometheus formatter tests
    ├── test_physics.py                # Bremsstrahlung physics & GOES converter tests
    └── test_preprocessing.py          # Saturation, despiking, and alignment tests
```

### Process Separation:
* **Ingestion Daemon (`src/pipeline_daemon.py`)**: Runs continuously at 1 Hz. It polls telemetry, applies dead-time corrections, filters cosmic rays, runs the thermal bremsstrahlung physics solver, commits the aligned state vector to the SQLite WAL database, and POSTs the payload to the gateway server.
* **Gateway Server (`src/dashboard/server.py`)**: A FastAPI server that ingests daemon payloads, triggers real-time nowcasts/forecasts, manages WebSocket client streams, and handles REST queries.

---

## 2. Getting Started & Installation

### Prerequisites
* Python 3.10 or higher
* Pip or Virtualenv

### Install Dependencies
Create a virtual environment and install the required libraries:
```bash
python -m venv venv
# On Windows
.\venv\Scripts\activate
# On macOS/Linux
source venv/bin/activate

pip install fastapi uvicorn torch xgboost scikit-learn numpy pandas scipy pytest
```

---

## 3. Running the Pipeline

To run the pipeline locally, you will need two terminal sessions:

### Step 1: Start the API Gateway & Dashboard Server
Run the FastAPI application. This serves the REST endpoints, receives telemetry POSTs, and hosts the WebSocket dashboard.
```bash
python -m src.dashboard.server
```
* The API will be available at `http://localhost:8000`
* The interactive web dashboard can be accessed at `http://localhost:8000/static/index.html`

### Step 2: Start the Ingestion Daemon
Run the daemon process which simulates real-time Aditya-L1 telemetry ingestion, processes physics solvers, and streams telemetry.
```bash
python -m src.pipeline_daemon
```

---

## 4. Running the Test Suite

A complete test suite is provided to verify physics solvers, pre-processing filters, feature engineering, and MLOps metrics:
```bash
pytest -v
```

The test suite covers:
* **Physics (`tests/test_physics.py`)**: Validates the numerical bremsstrahlung solver and GOES-flux integration.
* **Pre-processing (`tests/test_preprocessing.py`)**: Asserts dead-time correction limits and running median background filters.
* **Nowcasting (`tests/test_nowcasting.py`)**: Verifies multi-channel flare catalogue merging.
* **Forecasting (`tests/test_forecasting.py`)**: Evaluates feature causality and Carrington rotation validation splits.
* **Observability (`tests/test_observability.py`)**: Verifies Prometheus metric formats and JSON log serialization.

---

## 5. System Architecture & Methodology

### 5.1 Dual-Band Thermal Bremsstrahlung Solver (SoLEXS SXR)
Using the low-band (3-10 keV) and high-band (10-25 keV) fluxes, the physics preprocessor solves for coronal plasma temperature $T$ (in MK) using numerical binary search:
$$\text{ratio} = \frac{\int_{10}^{25} \exp(-E/T) dE}{\int_{3}^{10} \exp(-E/T) dE} = \frac{\exp(-10/T) - \exp(-25/T)}{\exp(-3/T) - \exp(-10/T)}$$
The solved $T$ is used to back-calculate Emission Measure (EM) and convert it into a standard calibrated GOES 1-8 Å equivalent flux (in W/m²).

### 5.2 12-Channel Feature Store
Every second, the forecasting pipeline extracts 12 physical features from the aligned telemetry stream, including:
* **`solexs_flux_adj` & `hel1os_flux_adj`**: Background-subtracted fluxes.
* **`solexs_diff_10`, `solexs_diff_60`, `solexs_diff_300`**: Telemetry derivative trends.
* **`hel1os_int_300`, `hel1os_int_600`, `hel1os_int_1800`**: Cumulative hard X-ray non-thermal energy deposition.
* **`hel1os_vol_60`**: Precursor fluctuation volatility.
* **`hardness_ratio_adj`**: High-to-low energy spectrum hardness.
* **`ndi`**: Neupert Deviation Index.

### 5.3 Forecast Blending Ensemble
* **Architecture**: A 50/50 weighted blend of a PyTorch LSTM sequence model (processed over a 300-second sliding history of 12-dimensional features) and an XGBoost/RandomForest tabular classifier.
* **Calibration**: Output probabilities are calibrated using Platt sigmoid scaling on out-of-fold Carrington rotations.
* **Model Metadata**: Registered under `models/latest/metadata.json` containing evaluated validation metrics (e.g. AUC-ROC, TPR, FAR, and Warning Lead Time).

---

## 6. API Endpoints & Observability

### REST Endpoints
* **`GET /health`**: Verifies SQLite DB connectivity and checks that the ingestion daemon heartbeat occurred within the last 10 seconds.
* **`GET /metrics`**: Exports real-time system performance counters, DB latency gauges, and ingestion lag in Prometheus text format.
* **`POST /api/telemetry`**: Ingests new telemetry state vectors (called by the pipeline daemon).
* **`GET /api/flares`**: Retrieves historical flare catalog items logged in the database.
* **`GET /api/forecast/latest`**: Returns the latest probabilistic warning forecast.

### WebSockets
* **`WS /ws/telemetry`**: Publishes a 1 Hz real-time stream of aligned telemetry, current nowcasting status, and forecast probability to all connected web dashboards.
