# Solar Flare Detector (SFD) v2

<p align="center"><img src="docs/dashboard.gif" alt="SFD dashboard replaying a C-class flare: X-ray light curves rise, the GOES class updates live and the 30-minute flare probability climbs to 95%" width="100%"></p>
<p align="center"><sub>The live dashboard replaying the 12 June C-class flare at 20× speed: SoLEXS/HEL1OS light curves, live GOES class, drift alerts and the 30-minute flare forecast.</sub></p>

An end-to-end automated space weather processing pipeline designed to ingest, align, nowcast, and forecast solar flares using telemetry from ISRO's Aditya-L1 satellite. This system integrates real-time data ingestion, physics-based telemetry processing, machine learning forecasting, statistical drift monitoring, and an interactive dashboard.

---

## 1. Directory Structure and Architecture

The project contains the following files and directories:

* `config.json`: Central configuration parameters for the pipeline, ingestion, nowcasting, forecasting, and dashboard.
* `context.md`: Context and scientific domain background.
* `README.md`: This file.
* `mlops/`
  * `feature_store/`
    * `definitions.py`: Feature engineering schema definitions.
  * `monitoring/`
    * `drift_detector.py`: Kolmogorov-Smirnov statistical drift and concept drift monitoring.
* `models/latest/`
  * `metadata.json`: Registered forecasting model metadata and performance metrics.
* `src/`
  * `config.py`: Central configuration loader.
  * `logging_config.py`: Structured JSON log formatter.
  * `pipeline_daemon.py`: High-cadence ingestion daemon managing alignment and feature ingestion.
  * `alerting/`
    * `router.py`: Outbound webhook alert routing.
  * `dashboard/`
    * `server.py`: FastAPI server hosting the REST endpoints and WebSockets interface.
    * `static/`: Frontend dashboard assets (index.html, app.js, style.css).
  * `forecasting/`
    * `features.py`: Feature engineering pipeline.
    * `model.py`: PyTorch LSTM and tabular model training and evaluation.
  * `ingestion/`
    * `contracts.py`: Telemetry data schema validation models.
    * `fits_parser.py`: Telemetry parser.
    * `interfaces.py`: Telemetry reader interfaces.
    * `simulator.py`: Ingestion simulator representing telemetry streams.
  * `nowcasting/`
    * `detector.py`: Nowcast flare classification and catalogue merging.
  * `preprocessing/`
    * `aligner.py`: Telemetry temporal alignment and resampling.
    * `physics.py`: Bremsstrahlung temperature and GOES flux solver.
    * `processor.py`: Dead-time correction, despiking, and quiet-Sun estimation.
  * `storage/`
    * `db.py`: SQLite database layer with Write-Ahead Logging.
* `tests/`
  * `test_forecasting.py`: Forecasting and feature engineering tests.
  * `test_nowcasting.py`: Flare cataloging and nowcast detection tests.
  * `test_observability.py`: Logging and metrics export tests.
  * `test_physics.py`: Bremsstrahlung solver and GOES converter tests.
  * `test_preprocessing.py`: Dead-time correction and alignment tests.

---

## 2. Core Features and Scientific Methods

### 2.1 Dual-Band Thermal Bremsstrahlung Solver
The pipeline utilizes soft X-ray observations from the Solar Low Energy X-ray Spectrometer (SoLEXS) on Aditya-L1. Using the low-band (3 to 10 keV) and high-band (10 to 25 keV) fluxes, the physics preprocessor solves for coronal plasma temperature ($T$ in MK) using a numeric binary search.

The flux ratio is defined as:
$$ratio = \frac{\int_{10}^{25} \exp(-E/T) dE}{\int_{3}^{10} \exp(-E/T) dE} = \frac{\exp(-10/T) - \exp(-25/T)}{\exp(-3/T) - \exp(-10/T)}$$

Once the temperature $T$ is solved, the system calculates the Emission Measure (EM) and converts it into a calibrated GOES 1-8 Å equivalent flux (in W/m²). This equivalent flux serves as the basis for nowcasting classification.

### 2.2 12-Channel Feature Store
The feature store extracts twelve rolling physical features from the aligned telemetry streams to feed the forecasting engine:
* `solexs_flux_adj` and `hel1os_flux_adj`: Background-subtracted fluxes.
* `solexs_diff_10`, `solexs_diff_60`, `solexs_diff_300`: Temporal derivatives capturing rate of flux changes.
* `hel1os_int_300`, `hel1os_int_600`, `hel1os_int_1800`: Cumulative hard X-ray energy depositions.
* `hel1os_vol_60`: Fluctuation volatility capturing high-frequency variability.
* `hardness_ratio_adj`: Ratio of high-to-low energy spectra indicating spectral hardening.
* `ndi`: Neupert Deviation Index measuring physical deviations from the Neupert relationship.

### 2.3 Ensemble Forecasting Model
The forecasting engine leverages a blended model of a PyTorch LSTM network (operating on a 300-second sequence of the 12-dimensional features) and a tabular model (XGBoost or RandomForest).
* **Calibration**: Output probabilities are calibrated using Platt sigmoid scaling to guarantee reliable probability scores.
* **Metadata**: Evaluating metrics are registered in `models/latest/metadata.json`, listing the Area Under the ROC Curve (AUC-ROC), True Positive Rate (TPR), False Alarm Rate (FAR), and Warning Lead Time.

### 2.4 MLOps Distribution Drift Monitor
The MLOps component runs statistical checks on incoming telemetry:
* **Feature Drift**: Employs Kolmogorov-Smirnov (KS) tests comparing the sliding window distribution of incoming features against the baseline training distribution. If statistical deviations exceed the significance level, a feature drift alert is raised.
* **Concept Drift**: Monitors model forecasting metrics over time. If the True Skill Statistic (TSS) degrades below the designated threshold, a concept drift alert is triggered.

### 2.5 Historical Replay and Warning Lead Time
The gateway server includes a fast-forward historical replay mode. The system streams recorded data sequences and computes the warning lead time. The lead time is the time difference between when the model's warning threshold is crossed and when the peak flux of the detected flare is reached. 

During replay, the frontend plots a dashed cyan overlay visualizing the HXR precursor integral (Neupert effect) as it accumulates before the soft X-ray thermal peak.

### 2.6 Interactive Web Dashboard
The web dashboard is an interactive frontend displaying:
* **Live Telemetry Charts**: Real-time plots of SoLEXS and HEL1OS fluxes, including the Neupert precursor overlay.
* **GOES Flare Class Tracker**: Visual feedback of the current flare magnitude (A, B, C, M, or X class).
* **Warning Lead Time Card**: Live tracking of the prediction lead time during flare events.
* **Data Drift Status Widget**: Highlighting the real-time statistical health of the ingestion pipeline.
* **Causal Simulation Panel**: Interactive sliders enabling users to manually inject custom fluxes and observe how the ML ensemble reacts to simulated solar events.

---

## 3. Getting Started

### 3.1 Installation
Create a virtual environment and install the required dependencies:
```bash
python -m venv venv
# On Windows
.\venv\Scripts\activate
# On macOS or Linux
source venv/bin/activate

pip install fastapi uvicorn torch xgboost scikit-learn numpy pandas scipy pytest
```

### 3.2 Running the Application

To run the complete pipeline locally, you will need two separate terminal sessions:

#### Step 1: Start the API Gateway and Web Server
This server handles client connections, processes incoming telemetry, and serves the dashboard:
```bash
python -m src.dashboard.server
```
The API is available at `http://localhost:8001`.
The interactive dashboard can be accessed directly at `http://localhost:8001/static/index.html`.

#### Step 2: Start the Ingestion Daemon
The daemon simulates Aditya-L1 telemetry streams at 1 Hz, aligns data streams, runs the physics solver, checks for data drift, and posts the results to the API gateway:
```bash
python -m src.pipeline_daemon
```

#### Step 3 (Optional): Trigger Historical Replay
To test the forecasting lead times and view the Neupert precursor integration, you can initiate a historical replay using the dashboard interface or by sending a POST request to `/api/replay/start` with a target file path.

---

## 4. API Reference and Observability

### REST Endpoints
* `GET /health`: Checks database connectivity and ensures the daemon has reported a heartbeat within the last 10 seconds.
* `GET /metrics`: Exports Prometheus format metrics including database write latency, ingestion lag, active connections, and event counts.
* `POST /api/telemetry/submit`: Ingests new telemetry state vectors.
* `GET /api/flares`: Retrieves logged historical flare events.
* `GET /api/forecast/latest`: Returns the most recent forecasting probability and calibration state.
* `POST /api/replay/start`: Initiates a fast-forward historical replay session.
* `POST /api/replay/stop`: Aborts the active replay session.

### WebSockets
* `WS /ws/telemetry`: Streams 1 Hz real-time telemetry, nowcast status, forecasting metrics, and drift flags to connected clients.

---

## 5. Running the Test Suite

Run the full automated test suite to verify the logic and physics solvers:
```bash
pytest -v
```
The test coverage includes:
* `tests/test_physics.py`: Asserts numerical correctness of the Bremsstrahlung solver and GOES conversions.
* `tests/test_preprocessing.py`: Validates noise filtering, despiking, and temporal alignment.
* `tests/test_nowcasting.py`: Verifies flare candidate detection and catalogue merging.
* `tests/test_forecasting.py`: Checks LSTM and XGBoost models, and rotation-based splits.
* `tests/test_observability.py`: Ensures Prometheus exporter formatting and structured logging configurations.
