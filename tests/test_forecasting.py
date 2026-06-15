import unittest
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta
from src.forecasting.features import FeatureExtractor
from src.forecasting.model import SolarFlareForecaster

class TestForecasting(unittest.TestCase):
    def setUp(self):
        self.extractor = FeatureExtractor()
        # Forecast horizon = 10s, lead latency = 2s for testing
        self.forecaster = SolarFlareForecaster(forecast_horizon_seconds=10, lead_latency_seconds=2)

    def test_feature_causality_and_columns(self):
        # Generate 20 rows of mock 1 Hz data
        timestamps = [datetime.now(timezone.utc) + timedelta(seconds=i) for i in range(20)]
        df = pd.DataFrame({
            "timestamp": timestamps,
            "solexs_flux": np.linspace(1e-7, 1e-6, 20),
            "solexs_bg": [1e-7] * 20,
            "hel1os_flux": np.linspace(10, 50, 20),
            "hel1os_bg": [10] * 20
        })
        
        feats_df = self.extractor.compute_features(df)
        
        # Check columns
        for col in self.extractor.get_feature_names():
            self.assertIn(col, feats_df.columns)
            
        # Check causality: index 0 should have 0.0 or valid past derivatives (no NaN propagation issues)
        self.assertFalse(feats_df["solexs_diff_10"].isna().any())

    def test_carrington_rotation_binning(self):
        # 1 Carrington rotation is ~27.27 days
        t1 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
        t2 = t1 + timedelta(days=28) # Should fall into next rotation index
        
        df = pd.DataFrame({"timestamp": [t1, t2]})
        rotations = self.forecaster.calculate_carrington_rotation(df["timestamp"])
        
        self.assertEqual(len(rotations.unique()), 2)
        self.assertEqual(rotations.iloc[1] - rotations.iloc[0], 1)

    def test_forecast_label_creation(self):
        # Generate 20 seconds of mock data
        # Inject a flare of 2.0e-5 (M class) peaking at index 15
        timestamps = [datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc) + timedelta(seconds=i) for i in range(20)]
        flux = [1e-7] * 20
        flux[15] = 2.0e-5 # Peak is at index 15
        
        df = pd.DataFrame({
            "timestamp": timestamps,
            "solexs_flux": flux
        })
        
        # Forecast horizon = 10s, lead latency = 2s
        # Prediction at time t predicts flare in [t + 2, t + 10]
        # For peak at 15:
        # - at t = 5: interval is [7, 15] (includes peak) -> Label = 1
        # - at t = 13: interval is [15, 23] (includes peak) -> Label = 1
        # - at t = 14: interval is [16, 24] (does not include peak at 15) -> Label = 0
        # - at t = 3: interval is [5, 13] (does not include peak at 15) -> Label = 0
        labels = self.forecaster.create_labels(df)
        
        self.assertEqual(labels.iloc[3], 0)
        self.assertEqual(labels.iloc[5], 1)
        self.assertEqual(labels.iloc[13], 1)
        self.assertEqual(labels.iloc[14], 0)

    def test_evaluate_performance_returns_required_keys(self):
        probs = np.linspace(0.1, 0.9, 20)
        y_val = np.array([idx % 2 for idx in range(20)])
        X_val = np.zeros((20, 12))
        res = self.forecaster.evaluate_performance(X_val, y_val, probs)
        required_keys = ["auc_roc", "tpr_at_threshold", "far_at_threshold", "avg_lead_time_seconds", "n_val_samples", "n_positive"]
        for key in required_keys:
            self.assertIn(key, res)

from src.nowcasting.detector import NowcastingDetector

class TestNowcasting(unittest.TestCase):
    def test_neupert_integral_resets_on_new_event(self):
        detector = NowcastingDetector()
        for _ in range(5):
            detector.compute_neupert_index(hxr_flux=50.0, hxr_bg=10.0, dt=1.0)
        self.assertEqual(detector._neupert_integral, 200.0)
        
        detector.active_sxr_event = None
        row = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "solexs_flux": 10.0,
            "solexs_bg": 1.0,
            "hel1os_flux": 1.0,
            "hel1os_bg": 1.0
        }
        detector.process_data_point(row)
        self.assertEqual(detector._neupert_integral, 0.0)

if __name__ == "__main__":
    unittest.main()
