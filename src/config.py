import os
import json
import logging
from typing import Any, Dict

logger = logging.getLogger("SolarConfigLoader")

class AppConfig:
    SFD_VERSION = "2.0.0"
    """
    Configuration Manager for the Solar Flare Intelligence Platform.
    Loads and parses config.json dynamically, supporting environment overrides.
    """
    _instance = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(AppConfig, cls).__new__(cls)
            cls._instance._load_config()
        return cls._instance

    def _load_config(self):
        # Allow path override from environment variables
        config_path = os.environ.get("SOLAR_PIPELINE_CONFIG", "config.json")
        
        if not os.path.exists(config_path):
            # Attempt to find it in parent directory relative to this src/ file
            alternative_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.json")
            if os.path.exists(alternative_path):
                config_path = alternative_path
                
        if os.path.exists(config_path):
            try:
                with open(config_path, "r") as f:
                    self._settings = json.load(f)
                logger.info(f"Successfully loaded configuration file from: {config_path}")
            except Exception as e:
                logger.error(f"Failed to parse config file: {str(e)}. Using default settings dict.")
                self._settings = {}
        else:
            logger.warning(f"Configuration file not found at: {config_path}. Using internal fallbacks.")
            self._settings = {}

    def get_section(self, section_name: str) -> Dict[str, Any]:
        """
        Returns a dictionary section from the configuration file.
        """
        return self._settings.get(section_name, {})

    @property
    def storage(self) -> Dict[str, Any]:
        defaults = {"db_path": "solar_flare_data.db", "max_history_seconds": 7200}
        defaults.update(self.get_section("storage"))
        return defaults

    @property
    def ingestion(self) -> Dict[str, Any]:
        defaults = {
            "cadence_seconds": 1.0,
            "solexs_bg_base": 5.0e-7,
            "hel1os_bg_base": 10.0,
            "solexs_dead_time_coef": 50000.0,
            "hel1os_dead_time_coef": 0.0001,
            "spike_prob": 0.0005,
            "dropout_prob": 0.01
        }
        defaults.update(self.get_section("ingestion"))
        return defaults

    @property
    def preprocessing(self) -> Dict[str, Any]:
        defaults = {
            "spike_window": 5,
            "spike_threshold": 5.0,
            "bg_window_size": 7200,
            "cap_dtf": 0.95,
            "max_gap_seconds": 15
        }
        defaults.update(self.get_section("preprocessing"))
        return defaults

    @property
    def nowcasting(self) -> Dict[str, Any]:
        defaults = {
            "sxr_k": 5.0,
            "hxr_k": 6.0,
            "merge_window_seconds": 1800
        }
        defaults.update(self.get_section("nowcasting"))
        return defaults

    @property
    def forecasting(self) -> Dict[str, Any]:
        defaults = {
            "forecast_horizon_seconds": 1800,
            "lead_latency_seconds": 60,
            "sequence_len": 300,
            "alpha": 1e-11,
            "n_estimators": 50,
            "max_depth": 4,
            "learning_rate": 0.05,
            "test_split_rotation_count": 2
        }
        defaults.update(self.get_section("forecasting"))
        return defaults

    @property
    def alerting(self) -> Dict[str, Any]:
        defaults = {"webhook_url": "http://localhost:8000/api/mock_webhook"}
        defaults.update(self.get_section("alerting"))
        return defaults

    @property
    def dashboard(self) -> Dict[str, Any]:
        defaults = {"port": 8000, "points_threshold": 500}
        defaults.update(self.get_section("dashboard"))
        return defaults
