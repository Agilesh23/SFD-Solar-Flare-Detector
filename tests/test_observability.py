import unittest
import json
import logging
from src.logging_config import JSONFormatter, MetricsRegistry, configure_structured_logging

class TestObservability(unittest.TestCase):
    def setUp(self):
        self.registry = MetricsRegistry()
        # Reset counters and gauges to a clean state for testing
        self.registry._init_metrics()

    def test_json_formatter(self):
        formatter = JSONFormatter()
        logger_name = "TestLogger"
        record = logging.LogRecord(
            name=logger_name,
            level=logging.INFO,
            pathname="test_file.py",
            lineno=42,
            msg="Testing structured log message",
            args=(),
            exc_info=None
        )
        
        formatted_str = formatter.format(record)
        log_json = json.loads(formatted_str)
        
        self.assertEqual(log_json["level"], "INFO")
        self.assertEqual(log_json["logger"], logger_name)
        self.assertEqual(log_json["message"], "Testing structured log message")
        self.assertIn("timestamp", log_json)

    def test_metrics_registry_gauges_and_counters(self):
        # Initial checks
        snapshot = self.registry.get_metrics_snapshot()
        self.assertEqual(snapshot["counters"]["processed_packets_total"], 0)
        self.assertEqual(snapshot["gauges"]["pipeline_processing_time_seconds"], 0.0)
        
        # Test counter increment
        self.registry.increment_counter("processed_packets_total", 5)
        self.registry.increment_counter("pipeline_errors_total", 1)
        
        # Test gauge update
        self.registry.set_gauge("pipeline_processing_time_seconds", 0.125)
        self.registry.set_gauge("latest_forecasting_probability", 0.75)
        
        snapshot = self.registry.get_metrics_snapshot()
        self.assertEqual(snapshot["counters"]["processed_packets_total"], 5)
        self.assertEqual(snapshot["counters"]["pipeline_errors_total"], 1)
        self.assertEqual(snapshot["gauges"]["pipeline_processing_time_seconds"], 0.125)
        self.assertEqual(snapshot["gauges"]["latest_forecasting_probability"], 0.75)

    def test_prometheus_formatting(self):
        self.registry.increment_counter("database_errors_total", 2)
        self.registry.set_gauge("database_write_time_seconds", 0.05)
        
        prom_str = self.registry.get_prometheus_metrics()
        
        self.assertIn("database_errors_total 2", prom_str)
        self.assertIn("database_write_time_seconds 0.05", prom_str)
        self.assertIn("# TYPE database_errors_total counter", prom_str)
        self.assertIn("# TYPE database_write_time_seconds gauge", prom_str)

if __name__ == "__main__":
    unittest.main()
