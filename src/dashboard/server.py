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

    class AlertSubmission(BaseModel):
        alert_time: str
        alert_type: str
        severity: str
        latency_seconds: float
        details: Dict[str, Any]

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
                "emission_measure": data.emission_measure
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
