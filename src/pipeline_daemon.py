import os
import sys
import time
import json
import logging
import urllib.request
import urllib.error
from datetime import datetime, timezone
import pandas as pd
import numpy as np

# Adjust path to import src
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import AppConfig
from src.logging_config import configure_structured_logging, MetricsRegistry
from src.ingestion.simulator import SolarFlareSimulator
from src.ingestion.contracts import AlignedStateVector, CalibratedFrame
from src.preprocessing.processor import TelemetryProcessor
from src.preprocessing.aligner import StreamAligner
from src.nowcasting.detector import NowcastingDetector
from src.forecasting.features import FeatureExtractor
from src.forecasting.model import SolarFlareForecaster
from src.alerting.router import AlertRouter
from src.storage.db import SolarFlareDatabase, LiveStateCache
from mlops.monitoring.drift_detector import SolarDriftDetector

SOLEXS_COUNTS_TO_FLUX = 1.0e-9  # approximate counts/s to W/m² scaling

# Configure structured JSON logging for daemon
configure_structured_logging(logging.INFO)
logger = logging.getLogger("SolarPipelineDaemon")

class SolarPipelineDaemon:
    def __init__(self):
        self.config = AppConfig()
        self.db = SolarFlareDatabase()
        self.state_cache = LiveStateCache(self.db)
        self.processor = TelemetryProcessor()
        self.aligner = StreamAligner()
        self.nowcaster = NowcastingDetector()
        self.extractor = FeatureExtractor()
        
        # Load or train forecasting model
        self.forecaster = SolarFlareForecaster()
        self.registry = MetricsRegistry()
        
        # Alert Router setup
        self.alert_router = AlertRouter()
        self.alert_router.register_handler(self._submit_alert_to_server)
        
        # Drift Detector setup
        self.drift_detector = SolarDriftDetector()
        
        # Ingestion API endpoints
        self.server_port = self.config.dashboard.get("port", 8000)
        self.submit_telemetry_url = f"http://localhost:{self.server_port}/api/telemetry/submit"
        self.submit_alert_url = f"http://localhost:{self.server_port}/api/alerts/submit"

    def _submit_alert_to_server(self, alert_payload: dict):
        """
        Relays active warning alerts to the web server for real-time WebSocket broadcast.
        """
        self.registry.increment_counter("active_alerts_total")
        try:
            data = json.dumps(alert_payload).encode("utf-8")
            req = urllib.request.Request(
                self.submit_alert_url, 
                data=data, 
                headers={'Content-Type': 'application/json'}
            )
            with urllib.request.urlopen(req, timeout=1.0) as f:
                f.read()
        except Exception:
            # Silently catch: server might be starting up or temporarily offline
            pass

    def _submit_telemetry_to_server(self, ws_payload: dict):
        """
        Relays processed 1 Hz state vectors to the web server.
        """
        try:
            data = json.dumps(ws_payload).encode("utf-8")
            req = urllib.request.Request(
                self.submit_telemetry_url, 
                data=data, 
                headers={'Content-Type': 'application/json'}
            )
            with urllib.request.urlopen(req, timeout=1.0) as f:
                f.read()
        except Exception:
            pass

    def run(self):
        logger.info("SFD v2.0.0 — Solar Flare Detector pipeline daemon starting.")
        logger.info("Initializing Telemetry Daemon...")
        
        pipeline_cfg = self.config.get_section("pipeline")
        mode = pipeline_cfg.get("mode", "simulator")
        
        if mode == "real":
            from src.ingestion.fits_parser import AdityadL1FitsParser
            solexs_dir = pipeline_cfg.get("solexs_dir", "")
            hel1os_dir = pipeline_cfg.get("hel1os_dir", "")
            parser = AdityadL1FitsParser(solexs_dir, hel1os_dir)
            files = parser.scan_and_sort_files()
            logger.info(f"Real Data Mode: Found {len(files['solexs'])} SoLEXS files and {len(files['hel1os'])} HEL1OS files.")
            
            start_time = None
            end_time = None
            st_str = pipeline_cfg.get("start_time")
            et_str = pipeline_cfg.get("end_time")
            if st_str:
                start_time = pd.to_datetime(st_str, utc=True).to_pydatetime()
            if et_str:
                end_time = pd.to_datetime(et_str, utc=True).to_pydatetime()
                
            df_day = parser.load_day(files["solexs"], files["hel1os"], start_time=start_time, end_time=end_time)
            
            drift_detector = self.drift_detector
            feature_extractor = self.extractor
            if mode == "real" and drift_detector is not None and len(df_day) >= 300:
                baseline_rows = df_day.head(300)
                baseline_features = []
                for _, row in baseline_rows.iterrows():
                    try:
                        features = feature_extractor.compute_features(row.to_dict())
                        if features is not None:
                            baseline_features.append(list(features.values()))
                    except Exception:
                        continue
                if len(baseline_features) >= 50:
                    drift_detector.baseline = np.array(baseline_features)
                    logger.info("Drift baseline rebuilt from first %d real rows", len(baseline_features))
                    
            stream = parser.iter_rows(df_day, speed_multiplier=pipeline_cfg.get("speed_multiplier", 1.0))
        else:
            sim = SolarFlareSimulator()
            
            # Model Registry Check: If no pre-trained model exists in models/latest/, train one inline
            latest_meta_path = os.path.join("models", "latest", "metadata.json")
            if not os.path.exists(latest_meta_path):
                logger.info("No pre-trained forecasting model found. Generating baseline training dataset...")
                hist_df = sim.generate_batch_dataset(duration_hours=24)
                hist_processed = self.processor.process_telemetry_batch(hist_df)
                hist_feats = self.extractor.compute_features(hist_processed.rename(columns={
                    "solexs_flux_clean": "solexs_flux",
                    "solexs_bg_flux": "solexs_bg",
                    "hel1os_flux_clean": "hel1os_flux",
                    "hel1os_bg_flux": "hel1os_bg"
                }))
                logger.info("Training baseline model...")
                self.forecaster.train(hist_feats)
                self.db.write_aligned_states_batch(hist_processed)
                
            stream = sim.stream_live()
            
        logger.info("Starting live processing loop...")
        last_speed_check_time = 0.0
        
        for packet_raw in stream:
            loop_start = time.time()
            self.registry.set_gauge("daemon_heartbeat_timestamp", loop_start)
            
            # Check for live speed multiplier updates every 5 seconds
            if loop_start - last_speed_check_time >= 5.0:
                last_speed_check_time = loop_start
                try:
                    config_path = os.environ.get("SOLAR_PIPELINE_CONFIG", "config.json")
                    if not os.path.exists(config_path):
                        config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.json")
                    if os.path.exists(config_path):
                        with open(config_path, "r") as f:
                            raw_cfg = json.load(f)
                        new_mult = raw_cfg.get("pipeline", {}).get("speed_multiplier", 1.0)
                        if mode == "real":
                            if parser.current_speed != new_mult:
                                logger.info(f"Dynamic speed update: updating playback speed from {parser.current_speed} to {new_mult}")
                                parser.current_speed = new_mult
                except Exception as ce:
                    logger.error(f"Failed to check speed multiplier config updates: {str(ce)}")
            
            try:
                # Map keys and set dtf if from real data source
                if packet_raw.get("source") == "real":
                    raw_counts = packet_raw.get("solexs_counts") or 0.0
                    packet_raw["solexs_flux_measured"] = float(raw_counts) * SOLEXS_COUNTS_TO_FLUX
                    packet_raw["hel1os_flux_measured"] = packet_raw.get("hel1os_flux")
                    packet_raw["solexs_dtf"] = 0.0
                    packet_raw["hel1os_dtf"] = 0.0
                
                ts = packet_raw["timestamp"]
                if isinstance(ts, str):
                    ts = datetime.fromisoformat(ts)
                elif hasattr(ts, "to_pydatetime"):
                    ts = ts.to_pydatetime()
                
                # Dynamic energy-band partitioning to feed the physical bremsstrahlung solver
                if packet_raw["solexs_flux_measured"] is not None and packet_raw.get("source") != "real":
                    # Partition SXR into low (3-10 keV) and high (10-25 keV) channels
                    low_frac = 0.70 + np.random.normal(0, 0.01)
                    high_frac = 0.30 + np.random.normal(0, 0.005)
                    
                    solexs_low_measured = packet_raw["solexs_flux_measured"] * low_frac
                    solexs_high_measured = packet_raw["solexs_flux_measured"] * high_frac
                    solexs_low_dtf = packet_raw["solexs_dtf"] * 0.95
                    solexs_high_dtf = packet_raw["solexs_dtf"] * 1.05
                else:
                    solexs_low_measured = None
                    solexs_high_measured = None
                    solexs_low_dtf = None
                    solexs_high_dtf = None
                
                if packet_raw.get("source") == "real":
                    solexs_raw = {
                        "timestamp": ts,
                        "solexs_flux_measured": packet_raw["solexs_flux_measured"],
                        "solexs_dtf": packet_raw["solexs_dtf"]
                    }
                else:
                    solexs_raw = {
                        "timestamp": ts,
                        "solexs_low_measured": solexs_low_measured,
                        "solexs_low_dtf": solexs_low_dtf,
                        "solexs_high_measured": solexs_high_measured,
                        "solexs_high_dtf": solexs_high_dtf
                    }
                
                hel1os_raw = {
                    "timestamp": ts,
                    "flux_measured": packet_raw["hel1os_flux_measured"],
                    "dead_time_fraction": packet_raw["hel1os_dtf"] or 0.0
                }
                
                df_slx_raw = pd.DataFrame([solexs_raw])
                df_h1o_raw = pd.DataFrame([hel1os_raw]).rename(columns={"flux_measured": "hel1os_flux_measured", "dead_time_fraction": "hel1os_dtf"})
                
                # Execute Processing
                df_slx_clean = self.processor.process_telemetry_batch(df_slx_raw)
                df_h1o_clean = self.processor.process_telemetry_batch(df_h1o_raw)
                
                slx_row = df_slx_clean.iloc[0]
                h1o_row = df_h1o_clean.iloc[0]
                
                frame_slx = CalibratedFrame(
                    instrument="SOLEXS",
                    timestamp=ts,
                    flux_measured=packet_raw["solexs_flux_measured"],
                    flux_corrected=slx_row["solexs_flux_clean"], # GOES flux
                    flux_clean=slx_row["solexs_flux_clean"],
                    background_flux=slx_row["solexs_bg_flux"],
                    background_sigma=slx_row["solexs_bg_sigma"],
                    is_saturated=bool(slx_row["solexs_saturated"]),
                    is_interpolated=False,
                    quality_status=slx_row["system_status"]
                )
                
                frame_h1o = CalibratedFrame(
                    instrument="HEL1OS",
                    timestamp=ts,
                    flux_measured=h1o_row["hel1os_flux_measured"],
                    flux_corrected=h1o_row["hel1os_flux_corrected"],
                    flux_clean=h1o_row["hel1os_flux_clean"],
                    background_flux=h1o_row["hel1os_bg_flux"],
                    background_sigma=h1o_row["hel1os_bg_sigma"],
                    is_saturated=bool(h1o_row["hel1os_saturated"]),
                    is_interpolated=False,
                    quality_status=h1o_row["system_status"]
                )
                
                self.aligner.push_frame(frame_slx)
                self.aligner.push_frame(frame_h1o)
                
                aligned = self.aligner.align_and_resample(ts)
                if aligned:
                    # Persist aligned telemetry to WAL SQLite
                    self.db.write_aligned_state(aligned)
                    self.state_cache.push(aligned)
                    
                    # Drift detection
                    drift_detected = False
                    drift_p_value = 1.0
                    window_df = self.state_cache.get_sliding_window_df(7200)
                    if len(window_df) >= 600:
                        baseline_flux = window_df["solexs_flux"].iloc[:300].values
                        current_flux = window_df["solexs_flux"].iloc[-300:].values
                        try:
                            drift_detected, drift_p_value = self.drift_detector.detect_feature_drift(baseline_flux, current_flux)
                        except Exception as de:
                            logger.error(f"Error executing drift detection: {str(de)}")
                            
                    if drift_detected:
                        self.alert_router.dispatch_alert(
                            alert_type="DISTRIBUTION_DRIFT",
                            severity="yellow",
                            details={"p_value": drift_p_value, "timestamp": ts.isoformat()}
                        )
                    
                    # Nowcasting evaluation
                    self.nowcaster.compute_neupert_index(aligned.hel1os_flux, aligned.hel1os_bg, dt=1.0)
                    event_summary, nowcast_triggered = self.nowcaster.process_data_point(aligned.to_dict())
                    if event_summary:
                        self.db.register_flare_event(
                            start_time=event_summary["start_time"],
                            peak_time=event_summary["peak_time"],
                            end_time=event_summary["end_time"],
                            peak_flux=event_summary["peak_flux"],
                            flare_class=event_summary["flare_class"],
                            confidence=event_summary["confidence"],
                            temperature_mk=aligned.to_dict().get("temperature_mk"),
                            hardness_ratio=aligned.hardness_ratio,
                            hxr_peak_flux=event_summary.get("hxr_peak_flux"),
                            hxr_peak_time=event_summary.get("hxr_peak_time"),
                            hxr_sxr_peak_offset_seconds=event_summary.get("hxr_sxr_peak_offset_seconds"),
                            neupert_index=self.nowcaster._neupert_integral
                        )
                        self.alert_router.dispatch_alert(
                            alert_type="FLARE_COMPLETED",
                            severity="orange" if "C" in event_summary["flare_class"] or "B" in event_summary["flare_class"] else "red",
                            details=event_summary
                        )
                    elif nowcast_triggered:
                        current_goes = self.nowcaster.get_goes_class(aligned.solexs_flux)
                        self.alert_router.dispatch_alert(
                            alert_type="FLARE_ACTIVE",
                            severity="red" if "X" in current_goes or "M" in current_goes else "orange",
                            details={"timestamp": ts.isoformat(), "class": current_goes, "solexs_flux": aligned.solexs_flux}
                        )
                    
                    # Forecasting evaluation
                    if len(window_df) >= 300:
                        feats_df = self.extractor.compute_features(window_df)
                        latest_features = feats_df.iloc[[-1]]
                        prob = float(self.forecaster.predict_probability(latest_features)[0])
                        self.registry.set_gauge("latest_forecasting_probability", prob)
                        
                        if prob > 0.80:
                            self.alert_router.dispatch_alert(
                                alert_type="FORECAST_CRITICAL",
                                severity="orange",
                                details={"timestamp": ts.isoformat(), "probability": prob}
                            )
                        elif prob > 0.50:
                            self.alert_router.dispatch_alert(
                                alert_type="FORECAST_ELEVATED",
                                severity="yellow",
                                details={"timestamp": ts.isoformat(), "probability": prob}
                            )
                    else:
                        prob = 0.0
                    
                    # Post real-time updates to API server for WebSocket relays
                    ws_payload = {
                        "timestamp": ts.isoformat(),
                        "solexs_flux": aligned.solexs_flux,
                        "solexs_bg": aligned.solexs_bg,
                        "solexs_saturated": aligned.solexs_saturated,
                        "hel1os_flux": aligned.hel1os_flux,
                        "hel1os_bg": aligned.hel1os_bg,
                        "hel1os_saturated": aligned.hel1os_saturated,
                        "hardness_ratio": aligned.hardness_ratio,
                        "forecast_prob": prob,
                        "system_status": aligned.system_status,
                        "temperature_mk": float(slx_row.get("solexs_temp", 2.0)),
                        "emission_measure": float(slx_row.get("solexs_em", 1e48)),
                        "goes_class": self.nowcaster.get_goes_class(aligned.solexs_flux),
                        "drift_detected": bool(drift_detected),
                        "drift_p_value": float(drift_p_value)
                    }
                    if mode == "real":
                        ws_payload["replay_timestamp"] = ts.isoformat()
                    self._submit_telemetry_to_server(ws_payload)

                # Track performance metrics
                execution_time = time.time() - loop_start
                if mode == "real":
                    ingestion_lag = 0.0
                else:
                    ingestion_lag = (datetime.now(timezone.utc) - ts).total_seconds()
                
                self.registry.set_gauge("pipeline_processing_time_seconds", execution_time)
                self.registry.set_gauge("pipeline_ingestion_lag_seconds", ingestion_lag)
                self.registry.increment_counter("processed_packets_total")
                
            except Exception as e:
                self.registry.increment_counter("pipeline_errors_total")
                logger.error(f"Execution failure in live telemetry pipeline loop step: {str(e)}", exc_info=True)

if __name__ == "__main__":
    daemon = SolarPipelineDaemon()
    daemon.run()
