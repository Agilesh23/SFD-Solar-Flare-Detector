import logging
from datetime import datetime, timezone
from typing import Dict, Any, List, Callable

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("SolarAlertRouter")

class AlertRouter:
    """
    Directs warning notifications to operational endpoints.
    Measures operational metrics including Ingestion-to-Alert Latency.
    """
    def __init__(self):
        self.handlers: List[Callable[[Dict[str, Any]], None]] = []
        # Store alert history for analytics
        self.alert_history: List[Dict[str, Any]] = []

    def register_handler(self, handler: Callable[[Dict[str, Any]], None]):
        self.handlers.append(handler)

    def dispatch_alert(self, alert_type: str, severity: str, details: Dict[str, Any]):
        """
        Dispatches structured alert objects to all registered outputs.
        Graded Alert Levels:
          - GREEN: Nominal solar status
          - YELLOW: Elevated flare probability forecast (> 50%)
          - ORANGE: Imminent flare risk (> 80% forecast) or active C-class nowcast
          - RED: Critical flare onset nowcast (M or X-class)
        """
        now = datetime.now(timezone.utc)
        
        # Calculate Ingestion-to-Alert latency if event timestamps are available
        event_time_str = details.get("timestamp") or details.get("start_time")
        latency_seconds = 0.0
        
        if event_time_str:
            try:
                if isinstance(event_time_str, datetime):
                    event_time = event_time_str
                else:
                    event_time = datetime.fromisoformat(str(event_time_str))
                
                # Enforce timezone comparison safety
                if event_time.tzinfo is None:
                    event_time = event_time.replace(tzinfo=timezone.utc)
                
                latency_seconds = (now - event_time).total_seconds()
            except Exception as e:
                logger.error(f"Failed to calculate alert latency: {str(e)}")
        
        alert_payload = {
            "alert_time": now.isoformat(),
            "alert_type": alert_type,
            "severity": severity.upper(),
            "latency_seconds": latency_seconds,
            "details": details
        }
        
        self.alert_history.append(alert_payload)
        
        # Log locally
        log_msg = f"ALERT DISPATCHED [{severity.upper()}] - Type: {alert_type}. Latency: {latency_seconds:.3f}s. Details: {details}"
        if severity.upper() == "RED":
            logger.critical(log_msg)
        elif severity.upper() == "ORANGE":
            logger.error(log_msg)
        elif severity.upper() == "YELLOW":
            logger.warning(log_msg)
        else:
            logger.info(log_msg)
            
        # Dispatch to all handlers (e.g. websocket broadcasters, webhooks, databases)
        for handler in self.handlers:
            try:
                handler(alert_payload)
            except Exception as e:
                logger.error(f"Alert handler error: {str(e)}")

    def get_alert_history(self) -> List[Dict[str, Any]]:
        return self.alert_history
