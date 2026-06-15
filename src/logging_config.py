import json
import logging
import time
import threading
from typing import Dict, Any, List

class JSONFormatter(logging.Formatter):
    """
    Log formatter that outputs logs as structured, parseable JSON lines.
    """
    def format(self, record: logging.LogRecord) -> str:
        log_data = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_data)

class MetricsRegistry:
    """
    Thread-safe registry for operational platform metrics.
    Tracks pipeline ingestion lag, latency, database times, and alert counts.
    """
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(MetricsRegistry, cls).__new__(cls)
                cls._instance._init_metrics()
            return cls._instance

    def _init_metrics(self):
        self.metrics_lock = threading.Lock()
        self.gauges: Dict[str, float] = {
            "pipeline_ingestion_lag_seconds": 0.0,
            "pipeline_processing_time_seconds": 0.0,
            "database_write_time_seconds": 0.0,
            "latest_forecasting_probability": 0.0,
            "daemon_heartbeat_timestamp": 0.0
        }
        self.counters: Dict[str, int] = {
            "processed_packets_total": 0,
            "active_alerts_total": 0,
            "database_errors_total": 0,
            "pipeline_errors_total": 0
        }

    def set_gauge(self, name: str, value: float):
        with self.metrics_lock:
            if name in self.gauges:
                self.gauges[name] = float(value)

    def increment_counter(self, name: str, amount: int = 1):
        with self.metrics_lock:
            if name in self.counters:
                self.counters[name] += amount

    def get_metrics_snapshot(self) -> Dict[str, Any]:
        with self.metrics_lock:
            return {
                "gauges": self.gauges.copy(),
                "counters": self.counters.copy(),
                "timestamp": time.time()
            }

    def get_prometheus_metrics(self) -> str:
        """
        Formats metrics snapshot in Prometheus-compatible plaintext format.
        """
        with self.metrics_lock:
            lines = []
            for name, val in self.counters.items():
                lines.append(f"# TYPE {name} counter")
                lines.append(f"{name} {val}")
            for name, val in self.gauges.items():
                lines.append(f"# TYPE {name} gauge")
                lines.append(f"{name} {val}")
            return "\n".join(lines) + "\n"

def configure_structured_logging(level=logging.INFO):
    """
    Reconfigures the root logger to use structured JSON logging.
    """
    root_logger = logging.getLogger()
    # Remove existing handlers to avoid duplicates
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
        
    handler = logging.StreamHandler()
    handler.setFormatter(JSONFormatter())
    root_logger.addHandler(handler)
    root_logger.setLevel(level)
    
    # Disable propagation of uvicorn default logs if configured
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
