# Context Document — Solar Flare Forecasting & Nowcasting using Aditya-L1

## Problem Overview

Solar flares are sudden, intense bursts of electromagnetic radiation caused by the release of magnetic energy stored in the Sun's atmosphere. These events pose a direct threat to Earth's technological infrastructure — disrupting satellite communications, degrading GPS accuracy, and inducing geomagnetic currents that can damage power grids. The ability to detect flares in real time (nowcasting) and predict them before they peak (forecasting) is essential for space weather preparedness.

This project builds an end-to-end algorithmic pipeline that ingests combined soft and hard X-ray time-series data from ISRO's Aditya-L1 mission to automatically detect and predict solar flares.

---

## Mission & Instrument Context

### Aditya-L1

Launched on **September 2, 2023**, Aditya-L1 is ISRO's first dedicated solar observation mission, positioned at the Sun-Earth Lagrange Point L1 (~1.5 million km from Earth). This vantage point provides an uninterrupted view of the Sun, enabling continuous monitoring without eclipses or occultations.

### Instruments Used

| Instrument | Full Name | Band | Role |
|---|---|---|---|
| **SoLEXS** | Solar Low Energy X-ray Spectrometer | Soft X-rays (1–30 KB / keV) | Captures the thermal emission profile of flares; soft X-ray flux is the standard basis for flare classification (A, B, C, M, X). |
| **HEL1OS** | High Energy L1 Orbiting X-ray Spectrometer | Hard X-rays (30–150 keV) | Captures non-thermal, impulsive emission produced by accelerated electrons; hard X-ray bursts typically precede the soft X-ray peak, offering early-warning signatures. |

### Why Both Bands Matter

- **Dual-Instrument Advantage:** Capturing both bands allows the nowcasting system to compute real-time plasma temperatures and emission measures (using soft X-rays), while allowing the forecasting model to capture early precursor hard X-ray spikes (which often occur minutes before the thermal peak).
- **Soft X-rays** define the flare's thermal evolution and its official GOES-style classification.
- **Hard X-rays** reveal the impulsive phase — the initial energy release — which often begins minutes before the soft X-ray peak.
- Combining both channels gives a more complete physical picture and a stronger basis for both detection and prediction.

---

## Core Objectives

1. **Nowcasting (Real-Time Detection & Classification)**
   - Detect ongoing solar flares automatically from live soft and hard X-ray light curves.
   - Classify detected flares by magnitude (B, C, M, X classes).
   - Merge independent detections from SoLEXS and HEL1OS into a unified master catalogue.

2. **Forecasting (Predictive Modelling)**
   - Identify precursor patterns in the X-ray time-series data that precede flare onset.
   - Train a model to estimate the probability of a flare occurring within the next *N* minutes.
   - Maximise the lead time between the alert and the flare peak while maintaining a low false alarm rate.

3. **Visualization & Alerting Interface**
   - Display real-time (or near-real-time) soft and hard X-ray light curves.
   - Trigger visual alerts when a flare is detected or a forecast threshold is crossed.

---

## Dataset

### Primary Data

- **Source:** ISRO ISSDC PRADAN Portal (https://pradan.issdc.gov.in)
- **Files:** SoLEXS Level-1 and HEL1OS Level-1 time-series data.
- **Format:** Instrument-specific formats readable via ISSDC-provided processing tools; typically FITS or ASCII light curves with timestamps and flux values across energy bins.

### Supplementary Data (Optional)

- **GOES X-ray Sensor (XRS):** Long-baseline soft X-ray flux (1–8 Å) for cross-validation and historical flare catalogues.
- **NOAA SWPC Flare Lists:** Official flare event catalogues with start, peak, and end times plus classifications — useful as ground-truth labels.
- **SDO/AIA & HMI:** EUV imagery and magnetogram data for context on active region morphology (if a multi-modal approach is pursued).

---

## Technical Approach

### Phase 1 — Data Ingestion & Exploration

- Download SoLEXS and HEL1OS Level-1 data from the PRADAN portal.
- Parse the time-series light curves (timestamp, flux per energy channel).
- Visualise representative flare events across both bands to understand morphology: the impulsive hard X-ray spike followed by the gradual soft X-ray rise and decay.

### Phase 2 — Nowcasting Pipeline

- **Per-channel detection:** Apply threshold-based or derivative-based algorithms independently to soft and hard X-ray light curves to flag flare candidates (e.g., flux exceeding *k*σ above a running background, sustained rise rate).
- **Classification:** Map detected soft X-ray peak flux to standard flare classes (B, C, M, X).
- **Catalogue merging:** Cross-match detections from both channels using temporal coincidence windows to produce a master flare catalogue with start time, peak time, end time, class, and confidence.

### Phase 3 — Forecasting Model

- **Feature engineering:** Extract time-windowed features from both channels — rolling statistics (mean, variance, skewness), rise rates, spectral hardness ratios (hard-to-soft flux ratio), recent flare history.
- **Model training:** Train a time-series classification or regression model (e.g., LSTM, Transformer, XGBoost on engineered features, or a hybrid) to predict the probability of a flare within a future window of *N* minutes.
- **Label construction:** Use the nowcasted/official catalogue to create binary labels — positive if a flare of class ≥ C occurs within the forecast horizon.
- **Evaluation focus:** True Positive Rate, False Alarm Rate, and lead time (minutes between alert and observed peak).

### Phase 4 — Interface & Alerting

- Build a dashboard that plots live (or replayed) SoLEXS and HEL1OS light curves.
- Overlay nowcast detections and forecast probabilities in real time.
- Trigger colour-coded visual alerts (e.g., yellow for elevated probability, red for imminent/detected flare).

---

## Evaluation Criteria

| Metric | Description |
|---|---|
| **Flare Detection Coverage** | Ability to detect flares across the full class range (B through X), including weaker events. |
| **True Positive Rate (TPR)** | Fraction of real flares correctly identified or predicted. |
| **False Alarm Rate (FAR)** | Fraction of alerts that do not correspond to an actual flare — must be minimised. |
| **Prediction Lead Time** | How far in advance (minutes) the forecast model raises an alert before the flare peak. |
| **Robustness** | Performance consistency across varying solar activity levels and data quality. |

---

## Tools & Technologies

- **Data access:** ISRO ISSDC PRADAN portal and its bundled processing software.
- **Languages:** Python (recommended) — with libraries such as `astropy`, `sunpy`, `pandas`, `numpy`, `scipy`.
- **ML/DL frameworks:** scikit-learn, XGBoost, PyTorch, or TensorFlow for forecasting models.
- **Visualization:** Matplotlib, Plotly, Streamlit, or Grafana for the alerting dashboard.
- **Any other open-source tools** as needed.

---

## Key Definitions

- **Nowcasting:** Real-time detection and classification of a solar flare as it is happening or immediately after onset.
- **Forecasting:** Prediction that a solar flare will occur within a specified future time window, issued before the event begins.
- **Soft X-rays:** Lower-energy X-ray photons (roughly 1–30 keV for SoLEXS) dominated by thermal bremsstrahlung from hot flare plasma.
- **Hard X-rays:** Higher-energy X-ray photons (roughly 30–150 keV for HEL1OS) produced by non-thermal processes — accelerated electrons colliding with denser solar material.
- **Flare Classification:** Standard GOES-based scale — A, B, C, M, X — each differing by a factor of 10 in peak soft X-ray flux (1–8 Å band).
- **GOES Class X:** The most intense flare category. Magnitude 5.0+ flares can trigger major geomagnetic storms, disabling communication satellites, degrading GPS accuracy, and inducing currents that damage electrical grids.
- **Lead Time:** The interval between the moment a forecast alert is issued and the observed flare peak time.

---

## Constraints & Considerations

- The pipeline must be fully automated — no manual intervention for detection or prediction.
- SoLEXS and HEL1OS data cadences and energy binning may differ; temporal alignment and interpolation will be necessary.
- Background subtraction is critical: the quiet-Sun soft X-ray background varies with the solar cycle.
- Class imbalance is expected — strong flares (M/X) are rare compared to weak events (B/C) and quiet periods.
- The forecasting model should report a calibrated probability, not just a binary flag, to enable threshold tuning by end users.
