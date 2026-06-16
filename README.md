# Solar Flare Detector (SFD) v2

*Note: Two terminals are required to run this program — this is normal and expected.*

The Solar Flare Detector (SFD) v2 is an automated space weather processing pipeline. It is designed to read, clean, and analyze telemetry streams from the Indian Space Research Organisation's (ISRO) **Aditya-L1** solar observatory mission. Positioned at Lagrange Point L1, the satellite monitors the Sun continuously. 

This application merges observations from two instruments: **SoLEXS** (which captures lower-energy, thermal "soft" X-rays) and **HEL1OS** (which captures higher-energy, non-thermal "hard" X-rays). By aligning these streams in real-time, the pipeline detects ongoing solar flares (nowcasting), classifies their physical intensity, warns of impending flares up to 30 minutes in advance (forecasting) using machine learning models, and alerts operators to anomalies such as data drift.

---

## Quick Start (Under 2 Minutes)

Get the simulator running quickly using the following minimum commands:

### Step 1: Install Dependencies
Open your terminal and run:
```bash
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

pip install fastapi "uvicorn[standard]" torch xgboost scikit-learn numpy pandas scipy pytest astropy
```

### Step 2: Start the Web Server (Terminal 1)
```bash
# Keep this terminal open
python -m src.dashboard.server
```

### Step 3: Start the Ingestion Daemon (Terminal 2)
Open a second terminal, activate the virtual environment, and run:
```bash
# Keep this terminal open
python -m src.pipeline_daemon
```

Open your browser and navigate to: [http://localhost:8001](http://localhost:8001). Click **Skip / Use Current Config** on the overlay panel to view the live simulator dashboard!

---

## Detailed Setup & Running Guide

This step-by-step guide is designed for beginners. It assumes no prior experience with Python, command-line terminals, or solar physics.

### 1. Prerequisites Check
Before running the program, you need to ensure Python is installed:
* **Check Python:** Open a terminal (Command Prompt/PowerShell on Windows, or Terminal on macOS) and type:
  ```bash
  python --version
  ```
  If this outputs `Python 3.10.x` or higher (e.g. `Python 3.13.9`), you are ready. If it fails or shows an older version, download and install the latest version from [python.org](https://www.python.org).
* **Check Pip:** Pip is the tool Python uses to install external packages. Check if it is working by typing:
  ```bash
  pip --version
  ```
  This should output a version number and path. It is installed automatically with Python.

### 2. Installing Dependencies
Make sure you are in the root directory of this project where `config.json` is located. Install the required Python libraries by typing:
```bash
pip install fastapi "uvicorn[standard]" torch xgboost scikit-learn numpy pandas scipy pytest astropy
```
Here is what each of these packages does in plain English:
* **fastapi**: Serves as the web backend framework to receive data packets and communicate with the web dashboard.
* **uvicorn**: A high-speed web server runner that executes the FastAPI code.
* **torch (PyTorch)**: A library used to execute the neural network sequence forecasting model.
* **xgboost**: A decision-tree machine learning library used to run the ensemble forecasting model.
* **scikit-learn**: A machine learning library used for baseline models and preprocessing.
* **numpy**: Handles high-performance mathematical and array computations.
* **pandas**: Used to organize, filter, and clean data in rows and columns.
* **scipy**: Provides scientific calculation utilities used for statistical monitoring.
* **pytest**: A test framework used to verify that the code works correctly.
* **astropy**: Used to read, write, and handle professional astronomy data formats (FITS files).

---

### 3. Running the Simulator

#### Option A: Simulator Mode (No Data Files Required)
The simulator generates mock solar cycles and solar flares, letting you test the system instantly.

1. **Start the API Server (Terminal 1):**
   Open your first terminal window, enter the project directory, activate your virtual environment, and run:
   ```bash
   python -m src.dashboard.server
   ```
   You will see startup messages concluding with:
   `INFO: Uvicorn running on http://0.0.0.0:8001 (Press CTRL+C to quit)`
   
2. **Start the Ingestion Daemon (Terminal 2):**
   Open a second terminal window, enter the project directory, activate your virtual environment, and run:
   ```bash
   python -m src.pipeline_daemon
   ```
   You will see logs outputting time steps, data alignment updates, and database write status confirmations:
   `INFO: Starting live processing loop...`

3. **Open the Dashboard:**
   Wait about 5 to 10 seconds for the daemon to build up initial telemetry history, then open your browser and navigate to:
   [http://localhost:8001](http://localhost:8001)
   
4. **Configuration Overlay:**
   Upon loading, a pre-flight panel will appear asking you to configure the data source. Click the grey **Skip / Use Current Config** button. The overlay will close, and the live charts will start streaming!

---

#### Option B: Real FITS Data Mode
To run the pipeline using real telemetry data recorded by the Aditya-L1 spacecraft, follow these steps:

1. **Place Telemetry Data Files:**
   Collect your telemetry files (see the *Data Files* section below) and place them in the correct folder directories on your computer (e.g. create a folder named `data` in the project root containing `solexs` and `hel1os` subfolders).

2. **Open the Configuration Panel:**
   Start the server and daemon terminals as described in the Simulator Mode. Open the web dashboard at: [http://localhost:8001](http://localhost:8001).

3. **Configure Paths:**
   On the pre-flight overlay, select **Real FITS Data**. Two folder path inputs will appear. Enter the absolute path to your folders (e.g., `data` or `C:\Project\Solar flare detection pipeline\data`).

4. **Scan Directories:**
   Click the **Scan Files** button. The dashboard will scan the folders and output a success line:
   `Found X SoLEXS files, Y HEL1OS files covering [AL1_SOLEXS_20260612_SDD2_L1.lc.gz to hel1os_20260612_czt1_12h.fits]`

5. **Set Time Boundaries (Optional):**
   You can choose to limit the analysis window by filling in the **Start Time** and **End Time** fields (e.g. setting them to look at a specific flare window, such as `2026-06-12T05:40:00` to `2026-06-12T06:30:00`). If left blank, the entire day will be processed.

6. **Set Playback Speed:**
   Adjust the slider for Playback Speed. 1x means playing the data in real-time (1 packet per second). 5x or 20x speeds up the playback to fast-forward through quiet solar periods.

7. **Start Analysis:**
   Click **Start Analysis**. The configuration will save, the overlay will disappear, and the real telemetry files will stream through the pipeline!

---

### 4. Understanding the Dashboard

* **Orange Line (SoLEXS / Soft X-Rays):** Measures thermal plasma heat emission. Higher values indicate that the Sun is hotter and solar flare activity is active.
* **Blue Line (HEL1OS / Hard X-Rays):** Measures non-thermal energetic particle acceleration. Spikes on this line represent physical particle impact bursts, which often happen *before* the thermal peak.
* **GOES Class:** Standard system classifying solar flare power (similar to the Richter scale for earthquakes). A is quiet, B and C are small, M is moderate (potential communication interruptions), and X is extreme (damaging communications and grids).
* **Forecast Probability:** A percentage showing the machine learning model's confidence that a solar flare of class C or higher will peak within the next 30 minutes.
* **Warning Lead Time:** A timer showing how far in advance the system warned you before the solar flare peaked. For example, a lead time of "312s" means the alarm went off 5 minutes and 12 seconds before the flare reached maximum intensity.
* **Operational Warnings:** A list of real-time event feeds. Red is a critical flare alarm, orange is an elevated alert, yellow is warning of a future event, and grey is system information.
* **Causal What-If Panel:** Interactive sliders that let you simulate custom conditions. Moving them changes SXR/HXR inputs and shows how the machine learning model would react.

---

### 5. Changing Playback Speed Live
While the program is running, you can adjust the playback speed dynamically. In the top-right header, find the slider labeled **Speed: 1.0x**. Dragging it to the left or right changes the speed immediately (with a 500ms debounce safety delay). The daemon will automatically pick up this change and adjust its sleep duration.

### 6. How to Stop the Program
To safely close down the pipeline:
1. Open the **Ingestion Daemon** terminal (Terminal 2) and press `Ctrl+C`.
2. Open the **API Server** terminal (Terminal 1) and press `Ctrl+C`.
Always close the daemon first to prevent it from sending telemetry packets to a closed port.

---

### 7. Common Troubleshooting

* **Port 8001 Already in Use:**
  If you see an address-already-in-use error, a server is already running on port 8001. Stop any background python tasks, or edit the `"port": 8001` key in `config.json` to use another port (e.g. `8002`).
* **"No module named X" Error:**
  Make sure you have activated your virtual environment (`.\venv\Scripts\activate` on Windows) and run `pip install` for all libraries.
* **Dashboard Shows "DISCONNECTED" (Orange Indicator):**
  This means the server is running but the ingestion daemon (Terminal 2) is not running or has crashed. Check Terminal 2 for errors and restart it with `python -m src.pipeline_daemon`.
* **No files found after scanning:**
  Double check that you have typed the folder paths correctly and that SoLEXS files match `*.lc.gz` and HEL1OS files match `*.fits`.
* **Data loads but nothing appears on the chart:**
  Ensure you have run the Ingestion Daemon (Terminal 2) in addition to the server. The charts require live telemetry submit packets to plot data.

---

## Directory Structure and Architecture

```text
SFD/
├── config.json                       # Central pipeline configuration parameters
├── context.md                        # Context and scientific domain background
├── README.md                         # This file (user guide and documentation)
├── mlops/
│   ├── feature_store/
│   │   └── definitions.py            # Feature engineering schema definitions
│   └── monitoring/
│       └── drift_detector.py         # Kolmogorov-Smirnov statistical drift and concept drift monitoring
├── models/
│   └── latest/
│       └── metadata.json             # Registered forecasting model metadata & performance metrics
├── src/
│   ├── config.py                     # Configuration loader
│   ├── logging_config.py             # Structured JSON log formatter
│   ├── pipeline_daemon.py            # High-cadence ingestion daemon managing alignment and ingestion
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
│   │   ├── fits_parser.py            # Telemetry FITS parser for real Aditya-L1 data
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
    ├── test_fits_parser.py           # Real FITS parser integration tests
    ├── test_forecasting.py           # ML forecasting tests (features, rotation-binning)
    ├── test_nowcasting.py             # Flare classification & catalogue merger tests
    ├── test_observability.py          # Structured logging & Prometheus formatter tests
    ├── test_physics.py                # Bremsstrahlung physics & GOES converter tests
    └── test_preprocessing.py          # Saturation, despiking, and alignment tests
```

---

## Data Files

The real-data playback mode loads Level-1 telemetry data files produced by the Aditya-L1 instruments. 

### Telemetry Formats
* **SoLEXS Data:** Composed of `.lc.gz` lightcurve files. These files contain UTC-convertible mission elapsed seconds (`TIME`) and raw X-ray count rates (`COUNTS`).
* **HEL1OS Data:** Composed of `.fits` files containing multiple binary table extensions (`CZT1_LC_BAND_*`). Each extension corresponds to a different energy channel band.
* **Dataset Pairing:** A complete day of observations requires **one SoLEXS file** paired with **two HEL1OS files** (covering the first 12 hours `_00h` and second 12 hours `_12h` respectively).

### File Acquisition
These data files are available on the official ISRO ISSDC PRADAN portal: [https://pradan.issdc.gov.in](https://pradan.issdc.gov.in).

### Recommended Folder Structure
For clean path mapping, organize your telemetry directories as follows:
```text
data/
├── solexs/
│   └── AL1_SOLEXS_20260612_SDD2_L1.lc.gz
└── hel1os/
    ├── hel1os_20260612_czt1_00h.fits
    └── hel1os_20260612_czt1_12h.fits
```

---

## SFD v2 — What's New

The v2 pipeline builds on the baseline ingestion architecture to deliver several key enhancements:

* **Real-Data Ingestion Path:** Added a complete, parallel ingestion pipeline alongside the simulator, parsing native FITS files directly.
* **Dual-Band Bremsstrahlung Physics Solver:** Solves for plasma temperatures and emission measures using dual-channel ratios, mapping them to calibrated physical fluxes.
* **Statistical Distribution Drift Monitor:** Automatically compares incoming telemetry distributions against baseline features using Kolmogorov-Smirnov (KS) tests to alert operators of sensor deviations.
* **Causal What-If Simulation:** Enables interactive dashboard analysis to observe how changes in soft and hard X-ray counts affect the machine learning model's forecasts.
* **Historical Replay Lead Time Tracking:** Integrates playback tools to measure forecast lead times relative to actual solar events.

---

## API Reference and Observability

### REST Endpoints
* `GET /health`: Checks database connectivity and ensures the daemon has reported a heartbeat within the last 10 seconds.
* `GET /metrics`: Exports Prometheus format metrics including database write latency, ingestion lag, active connections, and event counts.
* `POST /api/telemetry/submit`: Ingests new telemetry state vectors.
* `GET /api/flares`: Retrieves logged historical flare events.
* `GET /api/forecast/latest`: Returns the most recent forecasting probability and calibration state.
* `POST /api/replay/start`: Initiates a fast-forward historical replay session.
* `POST /api/replay/stop`: Aborts the active replay session.
* `GET /api/pipeline/config`: Returns the current pipeline configuration from `config.json`.
* `POST /api/pipeline/config`: Writes updated pipeline configurations (mode, dirs, time window, speed) to disk.
* `POST /api/pipeline/speed`: Performs hot updates of the playback speed multiplier.
* `GET /api/pipeline/files`: Scans and sorts files in the configured directories, confirming count and dates.

### WebSockets
* `WS /ws/live`: Streams real-time telemetry, nowcast alerts, forecasting probability, and system status flags to active web clients.

---

## Running the Test Suite

Run the full automated test suite containing 20 tests:
```bash
pytest -v
```
The test coverage includes:
* `tests/test_fits_parser.py`: Asserts correct sorting, MJD to UTC conversions, time window filters, and invalid speed bounds.
* `tests/test_physics.py`: Asserts numerical correctness of the Bremsstrahlung solver and GOES conversions.
* `tests/test_preprocessing.py`: Validates noise filtering, despiking, and temporal alignment.
* `tests/test_nowcasting.py`: Verifies flare candidate detection and catalogue merging.
* `tests/test_forecasting.py`: Checks LSTM and XGBoost models, and Carrington rotation splits.
* `tests/test_observability.py`: Ensures Prometheus exporter formatting and structured logging configurations.
