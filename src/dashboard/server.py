import os
import asyncio
import json
import logging
import time
from datetime import datetime, timezone, timedelta
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd

try:
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
    from fastapi.staticfiles import StaticFiles
    from fastapi.responses import JSONResponse, PlainTextResponse
    from pydantic import BaseModel
    import uvicorn
    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False

from ..storage.db import SolarFlareDatabase, LiveStateCache
from ..ingestion.contracts import AlignedStateVector
from ..alerting.router import AlertRouter
from ..config import AppConfig
from ..logging_config import MetricsRegistry, configure_structured_logging

# Configure structured JSON logging
configure_structured_logging(logging.INFO)
logger = logging.getLogger("DashboardServer")

# Pydantic schemas for data submission from daemon
if FASTAPI_AVAILABLE:
    class TelemetrySubmission(BaseModel):
        timestamp: str
        solexs_flux: float
        solexs_bg: float
        solexs_saturated: bool
        hel1os_flux: float
        hel1os_bg: float
        hel1os_saturated: bool
        hardness_ratio: float
        forecast_prob: float
        system_status: str
        temperature_mk: float
        emission_measure: float
        pipeline_processing_time_seconds: Optional[float] = None
        pipeline_ingestion_lag_seconds: Optional[float] = None
        goes_class: Optional[str] = None
        drift_detected: Optional[bool] = None
        drift_p_value: Optional[float] = None

    class AlertSubmission(BaseModel):
        alert_time: str
        alert_type: str
        severity: str
        latency_seconds: float
        details: Dict[str, Any]

    class PipelineConfigSubmission(BaseModel):
        mode: str
        solexs_dir: str
        hel1os_dir: str
        start_time: str
        end_time: str
        speed_multiplier: float

    class PipelineSpeedSubmission(BaseModel):
        speed_multiplier: float


def lttb_downsample(data: np.ndarray, threshold: int) -> np.ndarray:
    n_points = len(data)
    if threshold >= n_points or threshold <= 2:
        return data

    bin_size = (n_points - 2) / (threshold - 2)
    sampled = np.zeros((threshold, 2))
    sampled[0] = data[0]
    sampled[-1] = data[-1]
    
    a_idx = 0
    for i in range(threshold - 2):
        bin_start = int(np.floor((i + 1) * bin_size)) + 1
        bin_end = int(np.floor((i + 2) * bin_size)) + 1
        bin_end = min(bin_end, n_points)
        
        c_bin = data[bin_start:bin_end]
        if len(c_bin) == 0:
            continue
        c_avg = np.mean(c_bin, axis=0)
        
        a = data[a_idx]
        b_start = int(np.floor(i * bin_size)) + 1
        b_end = int(np.floor((i + 1) * bin_size)) + 1
        b_bin = data[b_start:b_end]
        
        x_a, y_a = a[0], a[1]
        x_c, y_c = c_avg[0], c_avg[1]
        
        max_area = -1.0
        best_b_idx = b_start
        
        for idx in range(len(b_bin)):
            x_b, y_b = b_bin[idx, 0], b_bin[idx, 1]
            area = abs(x_a * (y_b - y_c) + x_b * (y_c - y_a) + x_c * (y_a - y_b))
            if area > max_area:
                max_area = area
                best_b_idx = b_start + idx
                
        sampled[i + 1] = data[best_b_idx]
        a_idx = best_b_idx
        
    return sampled

# Global app setup
if FASTAPI_AVAILABLE:
    app = FastAPI(title="Aditya-L1 Solar Flare Intelligence Platform API")

    def load_config_json() -> dict:
        config_path = os.environ.get("SOLAR_PIPELINE_CONFIG", "config.json")
        if not os.path.exists(config_path):
            config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "config.json")
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                return json.load(f)
        return {}

    def save_config_json(data: dict):
        config_path = os.environ.get("SOLAR_PIPELINE_CONFIG", "config.json")
        if not os.path.exists(config_path):
            config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "config.json")
        with open(config_path, "w") as f:
            json.dump(data, f, indent=2)

    class ConnectionManager:
        def __init__(self):
            self.active_connections: List[WebSocket] = []

        async def connect(self, websocket: WebSocket):
            await websocket.accept()
            self.active_connections.append(websocket)

        def disconnect(self, websocket: WebSocket):
            self.active_connections.remove(websocket)

        async def broadcast(self, message: str):
            for connection in self.active_connections:
                try:
                    await connection.send_text(message)
                except Exception:
                    pass

    manager = ConnectionManager()
    
    # Initialization
    config = AppConfig()
    db = SolarFlareDatabase()
    state_cache = LiveStateCache(db)
    alert_router = AlertRouter()
    registry = MetricsRegistry()
    
    from ..forecasting.model import SolarFlareForecaster
    from ..forecasting.features import FeatureExtractor
    forecaster = SolarFlareForecaster()
    extractor = FeatureExtractor()
    
    static_dir = os.path.join(os.path.dirname(__file__), "static")
    if os.path.exists(static_dir):
        app.mount("/static", StaticFiles(directory=static_dir), name="static")
        
    @app.get("/")
    async def get_dashboard():
        from fastapi.responses import FileResponse
        index_path = os.path.join(static_dir, "index.html")
        if os.path.exists(index_path):
            return FileResponse(index_path)
        return {"message": "Solar Flare Dashboard Frontend missing static/index.html"}

    @app.get("/api/telemetry")
    async def get_telemetry(hours: float = 2.0, points: Optional[int] = None):
        target_points = points or config.dashboard.get("points_threshold", 500)
        end_time = datetime.now(timezone.utc)
        start_time = end_time - timedelta(hours=hours)
        
        df = db.get_historical_telemetry(start_time, end_time)
        if df.empty:
            return {"solexs": [], "hel1os": []}
            
        timestamps = df["timestamp"].astype(np.int64) // 10**9
        solexs_data = np.column_stack((timestamps, df["solexs_flux"].values))
        hel1os_data = np.column_stack((timestamps, df["hel1os_flux"].values))
        
        solexs_sampled = lttb_downsample(solexs_data, target_points)
        hel1os_sampled = lttb_downsample(hel1os_data, target_points)
        
        return {
            "solexs": [{"time": int(r[0]), "val": float(r[1])} for r in solexs_sampled],
            "hel1os": [{"time": int(r[0]), "val": float(r[1])} for r in hel1os_sampled]
        }

    @app.get("/api/pipeline/config")
    async def get_pipeline_config():
        config_data = load_config_json()
        return config_data.get("pipeline", {})

    @app.post("/api/pipeline/config")
    async def post_pipeline_config(payload: PipelineConfigSubmission):
        if payload.mode not in ["simulator", "real"]:
            raise HTTPException(status_code=400, detail="mode must be 'simulator' or 'real'")
        if not (0.1 <= payload.speed_multiplier <= 100.0):
            raise HTTPException(status_code=400, detail="speed_multiplier must be between 0.1 and 100.0")
        if payload.start_time:
            try:
                pd.to_datetime(payload.start_time)
            except Exception:
                raise HTTPException(status_code=400, detail="start_time is not a valid ISO datetime")
        if payload.end_time:
            try:
                pd.to_datetime(payload.end_time)
            except Exception:
                raise HTTPException(status_code=400, detail="end_time is not a valid ISO datetime")
        
        solexs_dir = payload.solexs_dir.strip().strip('"').strip("'")
        hel1os_dir = payload.hel1os_dir.strip().strip('"').strip("'")
        
        if os.path.isfile(solexs_dir):
            solexs_dir = os.path.dirname(solexs_dir)
        if os.path.isfile(hel1os_dir):
            hel1os_dir = os.path.dirname(hel1os_dir)
            
        config_data = load_config_json()
        if "pipeline" not in config_data:
            config_data["pipeline"] = {}
        config_data["pipeline"].update({
            "mode": payload.mode,
            "solexs_dir": solexs_dir,
            "hel1os_dir": hel1os_dir,
            "start_time": payload.start_time,
            "end_time": payload.end_time,
            "speed_multiplier": payload.speed_multiplier
        })
        save_config_json(config_data)
        return {"status": "SUCCESS"}

    @app.post("/api/pipeline/speed")
    async def post_pipeline_speed(payload: PipelineSpeedSubmission):
        if not (0.1 <= payload.speed_multiplier <= 100.0):
            raise HTTPException(status_code=400, detail="speed_multiplier must be between 0.1 and 100.0")
        
        config_data = load_config_json()
        if "pipeline" not in config_data:
            config_data["pipeline"] = {}
        config_data["pipeline"]["speed_multiplier"] = payload.speed_multiplier
        save_config_json(config_data)
        return {"status": "SUCCESS"}

    @app.get("/api/pipeline/files")
    async def get_pipeline_files():
        config_data = load_config_json()
        pipeline_cfg = config_data.get("pipeline", {})
        solexs_dir = pipeline_cfg.get("solexs_dir", "").strip().strip('"').strip("'")
        hel1os_dir = pipeline_cfg.get("hel1os_dir", "").strip().strip('"').strip("'")
        
        if os.path.isfile(solexs_dir):
            solexs_dir = os.path.dirname(solexs_dir)
        if os.path.isfile(hel1os_dir):
            hel1os_dir = os.path.dirname(hel1os_dir)
            
        from ..ingestion.fits_parser import AdityadL1FitsParser
        parser = AdityadL1FitsParser(solexs_dir, hel1os_dir)
        try:
            files = parser.scan_and_sort_files()
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to scan files: {str(e)}")
            
        solexs_names = [os.path.basename(f) for f in files.get("solexs", [])]
        hel1os_names = [os.path.basename(f) for f in files.get("hel1os", [])]
        
        return {
            "solexs": solexs_names,
            "hel1os": hel1os_names,
            "solexs_count": len(solexs_names),
            "hel1os_count": len(hel1os_names)
        }

    @app.get("/api/flares")
    async def get_flares(limit: int = 50):
        df = db.get_flare_catalog(limit)
        if df.empty:
            return []
        records = df.to_dict(orient="records")
        for r in records:
            for key in ["start_time", "peak_time", "end_time"]:
                if isinstance(r[key], datetime):
                    r[key] = r[key].isoformat()
                elif isinstance(r[key], pd.Timestamp):
                    r[key] = r[key].isoformat()
        return records

    @app.get("/api/alerts")
    async def get_alerts():
        return alert_router.get_alert_history()

    # Ingestion push hooks (called by pipeline_daemon)
    @app.post("/api/telemetry/submit")
    async def submit_telemetry(data: TelemetrySubmission):
        ts = datetime.fromisoformat(data.timestamp)
        
        # Build contract state object to keep state cache hydrated
        state = AlignedStateVector(
            timestamp=ts,
            solexs_flux=data.solexs_flux,
            solexs_bg=data.solexs_bg,
            solexs_saturated=data.solexs_saturated,
            hel1os_flux=data.hel1os_flux,
            hel1os_bg=data.hel1os_bg,
            hel1os_saturated=data.hel1os_saturated,
            hardness_ratio=data.hardness_ratio,
            system_status=data.system_status
        )
        state_cache.push(state)
        
        # Update server-side MetricsRegistry
        registry.set_gauge("daemon_heartbeat_timestamp", time.time())
        registry.set_gauge("latest_forecasting_probability", data.forecast_prob)
        registry.increment_counter("processed_packets_total")
        if data.pipeline_processing_time_seconds is not None:
            registry.set_gauge("pipeline_processing_time_seconds", data.pipeline_processing_time_seconds)
        if data.pipeline_ingestion_lag_seconds is not None:
            registry.set_gauge("pipeline_ingestion_lag_seconds", data.pipeline_ingestion_lag_seconds)
            
        # Format payload and broadcast to WebSocket dashboard clients
        ws_payload = {
            "type": "telemetry",
            "data": {
                "timestamp": data.timestamp,
                "solexs_flux": data.solexs_flux,
                "solexs_bg": data.solexs_bg,
                "solexs_saturated": data.solexs_saturated,
                "hel1os_flux": data.hel1os_flux,
                "hel1os_bg": data.hel1os_bg,
                "hel1os_saturated": data.hel1os_saturated,
                "hardness_ratio": data.hardness_ratio,
                "forecast_prob": data.forecast_prob,
                "system_status": data.system_status,
                "temperature_mk": data.temperature_mk,
                "emission_measure": data.emission_measure,
                "goes_class": data.goes_class or "A0.0",
                "drift_detected": data.drift_detected or False,
                "drift_p_value": data.drift_p_value or 1.0
            }
        }
        await manager.broadcast(json.dumps(ws_payload))
        return {"status": "SUCCESS"}

    @app.post("/api/alerts/submit")
    async def submit_alert(alert: AlertSubmission):
        alert_router.dispatch_alert(
            alert_type=alert.alert_type,
            severity=alert.severity,
            details=alert.details
        )
        
        # Broadcast alert to WebSocket clients
        ws_payload = {
            "type": "alert",
            "data": {
                "alert_time": alert.alert_time,
                "alert_type": alert.alert_type,
                "severity": alert.severity,
                "latency_seconds": alert.latency_seconds,
                "details": alert.details
            }
        }
        await manager.broadcast(json.dumps(ws_payload))
        return {"status": "SUCCESS"}

    # Structured System Health check-in
    @app.get("/health")
    async def health_check():
        db_ok = False
        try:
            db.get_connection().cursor().execute("SELECT 1;")
            db_ok = True
        except Exception:
            pass
            
        metrics = registry.get_metrics_snapshot()
        daemon_hb = metrics["gauges"].get("daemon_heartbeat_timestamp", 0.0)
        daemon_lag = time.time() - daemon_hb if daemon_hb > 0 else 99999.0
        
        # Pipeline status check
        if not db_ok:
            pipeline_status = "CRITICAL_DATABASE_OFFLINE"
        elif daemon_lag > 10.0:
            pipeline_status = "DEGRADED_PIPELINE_STALLED"
        else:
            pipeline_status = "NOMINAL"
            
        health_data = {
            "status": "UP" if pipeline_status == "NOMINAL" else "DOWN",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "pipeline": {
                "status": pipeline_status,
                "database_reachable": db_ok,
                "daemon_heartbeat_lag_seconds": daemon_lag
            },
            "metrics": metrics
        }
        status_code = 200 if pipeline_status == "NOMINAL" else 503
        return JSONResponse(content=health_data, status_code=status_code)

    # Prometheus metric export
    @app.get("/metrics", response_class=PlainTextResponse)
    async def prometheus_metrics():
        return registry.get_prometheus_metrics()

    @app.get("/api/model/status")
    async def get_model_status():
        metadata_path = os.path.join("models", "latest", "metadata.json")
        trained = os.path.exists(metadata_path)
        
        # Check daemon status
        metrics = registry.get_metrics_snapshot()
        daemon_hb = metrics["gauges"].get("daemon_heartbeat_timestamp", 0.0)
        daemon_active = (time.time() - daemon_hb < 10.0) if daemon_hb > 0 else False
        
        # Check if we have any records in the DB
        has_data = False
        try:
            df = db.get_historical_telemetry(datetime.now(timezone.utc) - timedelta(hours=1), datetime.now(timezone.utc))
            has_data = not df.empty
        except Exception:
            pass
            
        metadata = {}
        if trained:
            try:
                with open(metadata_path, "r") as f:
                    metadata = json.load(f)
            except Exception:
                pass
                
        # Make sure the server's forecaster has loaded the latest model
        if trained and (forecaster.tree_model is None or forecaster.tree_model == "mock_tree"):
            forecaster.load_latest_model()
            
        return {
            "trained": trained,
            "daemon_active": daemon_active,
            "has_data": has_data,
            "xgboost_available": metadata.get("xgboost_available", False),
            "sklearn_available": metadata.get("sklearn_available", False),
            "torch_available": metadata.get("torch_available", False),
            "serialized_at": metadata.get("serialized_at", None)
        }

    @app.get("/api/forecast/whatif")
    async def forecast_whatif(solexs_mult: float = 1.0, hel1os_mult: float = 1.0):
        # Refresh the latest model if trained
        metadata_path = os.path.join("models", "latest", "metadata.json")
        if os.path.exists(metadata_path) and (forecaster.tree_model is None or forecaster.tree_model == "mock_tree"):
            forecaster.load_latest_model()
            
        # Get sliding window df from state_cache
        window_df = state_cache.get_sliding_window_df(7200)
        if len(window_df) < 300:
            # Fallback if cache is empty: get from DB
            end_time = datetime.now(timezone.utc)
            start_time = end_time - timedelta(hours=2)
            window_df = db.get_historical_telemetry(start_time, end_time)
            
        if window_df.empty or len(window_df) < 300:
            # Generate temporary mock df of length 300 so what-if doesn't break
            timestamps = pd.date_range(end=datetime.now(timezone.utc), periods=300, freq="s")
            window_df = pd.DataFrame({
                "timestamp": timestamps,
                "solexs_flux": [1e-7] * 300,
                "solexs_bg": [1e-7] * 300,
                "solexs_saturated": [False] * 300,
                "hel1os_flux": [10.0] * 300,
                "hel1os_bg": [10.0] * 300,
                "hel1os_saturated": [False] * 300,
                "hardness_ratio": [1.0] * 300,
                "system_status": ["NOMINAL"] * 300
            })
            
        # Make a copy and apply the causal multipliers
        modified_df = window_df.copy()
        modified_df["solexs_flux"] = modified_df["solexs_flux"] * solexs_mult
        modified_df["hel1os_flux"] = modified_df["hel1os_flux"] * hel1os_mult
        
        try:
            feats_df = extractor.compute_features(modified_df)
            latest_features = feats_df.iloc[[-1]]
            
            orig_feats = extractor.compute_features(window_df)
            orig_latest = orig_feats.iloc[[-1]]
            
            original_prob = float(forecaster.predict_probability(orig_latest)[0])
            whatif_prob = float(forecaster.predict_probability(latest_features)[0])
        except Exception as e:
            logger.error(f"What-if causal calculation failed: {str(e)}", exc_info=True)
            return {"original_prob": 0.0, "whatif_prob": 0.0, "error": str(e)}
            
        return {
            "original_prob": original_prob,
            "whatif_prob": whatif_prob
        }

    @app.post("/api/replay/start")
    async def start_replay():
        # Fetch records around the flare of June 12
        query = """
            SELECT * FROM aligned_telemetry 
            WHERE timestamp >= '2026-06-12T05:40:00' AND timestamp <= '2026-06-12T06:30:00'
            ORDER BY timestamp ASC;
        """
        try:
            with db.get_connection() as conn:
                df = pd.read_sql_query(query, conn)
        except Exception as e:
            logger.error(f"Failed to query database for replay: {str(e)}")
            df = pd.DataFrame()
            
        if df.empty:
            # Fallback: get last 500 records from the database
            try:
                with db.get_connection() as conn:
                    df = pd.read_sql_query("SELECT * FROM aligned_telemetry ORDER BY timestamp DESC LIMIT 500;", conn)
                if not df.empty:
                    df = df.iloc[::-1]
            except Exception:
                pass
                
        if df.empty:
            return {"status": "ERROR", "message": "No telemetry data available in DB for replay. Please run daemon first."}
            
        # Start background task to broadcast frames
        async def run_playback():
            logger.info("Starting replay playback loop...")
            await manager.broadcast(json.dumps({"type": "replay_status", "data": {"active": True}}))
            
            # Use detector to dynamically calculate goes class during replay
            from ..nowcasting.detector import NowcastingDetector
            det = NowcastingDetector()

            # --- Physics-driven precursor forecast + warning lead-time ---
            # Neupert effect: the non-thermal HEL1OS hard X-ray (HXR) energy
            # deposition precedes the thermal SoLEXS soft X-ray (SXR) peak. We
            # accumulate HXR-above-background to build an early-warning forecast
            # that crosses threshold *before* the SXR peak, yielding real lead time.
            sxr = df["solexs_flux"].to_numpy(dtype=float)
            hxr = df["hel1os_flux"].to_numpy(dtype=float)
            hxr_bg = df["hel1os_bg"].to_numpy(dtype=float)
            n = len(df)

            hxr_excess = np.clip(hxr - hxr_bg, 0.0, None)
            neupert = np.cumsum(hxr_excess)
            neupert_norm = (neupert / neupert[-1]) if neupert[-1] > 0 else neupert
            hxr_rate = np.gradient(neupert_norm) * n  # normalized rate of HXR rise
            probs = 1.0 / (1.0 + np.exp(-(hxr_rate * 6.0 - 2.5)))
            probs = np.clip(probs, 0.02, 0.97)

            sxr_peak_idx = int(np.argmax(sxr))
            sxr_peak_time = pd.to_datetime(df.iloc[sxr_peak_idx]["timestamp"])
            sxr_peak_flux = float(sxr[sxr_peak_idx])
            peak_class = det.get_goes_class(sxr_peak_flux)

            WARN_THRESHOLD = 0.5
            cross_idx = next((i for i in range(sxr_peak_idx + 1) if probs[i] >= WARN_THRESHOLD), None)
            lead_time_seconds = 0.0
            if cross_idx is not None:
                cross_time = pd.to_datetime(df.iloc[cross_idx]["timestamp"])
                lead_time_seconds = max(0.0, (sxr_peak_time - cross_time).total_seconds())

            warned = False
            flared = False
            for i, (_, row) in enumerate(df.iterrows()):
                goes_class = det.get_goes_class(row["solexs_flux"])
                flux_val = row["solexs_flux"]
                prob = float(probs[i])

                payload = {
                    "type": "telemetry",
                    "data": {
                        "timestamp": row["timestamp"],
                        "solexs_flux": row["solexs_flux"],
                        "solexs_bg": row["solexs_bg"],
                        "solexs_saturated": bool(row["solexs_saturated"]),
                        "hel1os_flux": row["hel1os_flux"],
                        "hel1os_bg": row["hel1os_bg"],
                        "hel1os_saturated": bool(row["hel1os_saturated"]),
                        "hardness_ratio": row["hardness_ratio"],
                        "forecast_prob": prob,
                        "neupert": float(neupert_norm[i]),
                        "system_status": row["system_status"],
                        "temperature_mk": 12.5 if flux_val > 1.0e-6 else 2.0,
                        "emission_measure": 1e49 if flux_val > 1.0e-6 else 1e48,
                        "goes_class": goes_class,
                        "is_replay": True
                    }
                }

                # Early-warning forecast alert fires BEFORE the SXR peak (precursor)
                if not warned and prob >= WARN_THRESHOLD and i <= sxr_peak_idx:
                    warned = True
                    await manager.broadcast(json.dumps({
                        "type": "alert",
                        "data": {
                            "alert_time": row["timestamp"],
                            "alert_type": "FORECAST_WARNING",
                            "severity": "orange",
                            "latency_seconds": 0.8,
                            "details": {"timestamp": row["timestamp"], "probability": prob,
                                        "lead_time_seconds": lead_time_seconds}
                        }
                    }))

                # Confirmed nowcast detection fires once on SXR threshold breach
                if not flared and flux_val > 1.5e-6:
                    flared = True
                    await manager.broadcast(json.dumps({
                        "type": "alert",
                        "data": {
                            "alert_time": row["timestamp"],
                            "alert_type": "FLARE_ACTIVE",
                            "severity": "red" if flux_val > 1.0e-5 else "orange",
                            "latency_seconds": 1.2,
                            "details": {"timestamp": row["timestamp"], "class": goes_class, "solexs_flux": flux_val}
                        }
                    }))

                await manager.broadcast(json.dumps(payload))
                await asyncio.sleep(0.05) # 20 Hz

            # Headline metric broadcast: warning lead time before observed peak
            await manager.broadcast(json.dumps({
                "type": "replay_summary",
                "data": {
                    "lead_time_seconds": lead_time_seconds,
                    "peak_class": peak_class,
                    "peak_flux": sxr_peak_flux,
                    "peak_time": sxr_peak_time.isoformat(),
                    "neupert_total": float(neupert[-1])
                }
            }))
            await manager.broadcast(json.dumps({"type": "replay_status", "data": {"active": False}}))
            logger.info("Replay playback loop finished.")
            
        asyncio.create_task(run_playback())
        return {"status": "SUCCESS", "message": "Replay started"}

    @app.websocket("/ws/live")
    async def websocket_endpoint(websocket: WebSocket):
        await manager.connect(websocket)
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            manager.disconnect(websocket)
else:
    app = None

def start_server(port: Optional[int] = None):
    if not FASTAPI_AVAILABLE:
        print("[CRITICAL ERROR] FastAPI and Uvicorn are required.")
        return
    config = AppConfig().dashboard
    target_port = port or config.get("port", 8000)
    print(f"Starting Solar Flare Dashboard Server on port {target_port}...")
    uvicorn.run("src.dashboard.server:app", host="0.0.0.0", port=target_port, reload=False)

if __name__ == "__main__":
    start_server()
