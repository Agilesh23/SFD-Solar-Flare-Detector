import unittest
import numpy as np
import pandas as pd
from src.preprocessing.processor import TelemetryProcessor

class TestPreprocessing(unittest.TestCase):
    def setUp(self):
        self.processor = TelemetryProcessor(spike_window=5, spike_threshold=3.0, bg_window_size=100)

    def test_dead_time_correction(self):
        # Corrected = Measured / (1 - DTF)
        measured = pd.Series([100.0, 200.0, 50.0])
        dtf = pd.Series([0.1, 0.5, 0.0])
        
        corrected, sat_flags = self.processor.correct_dead_time(measured, dtf)
        
        self.assertAlmostEqual(corrected.iloc[0], 111.11111111)
        self.assertAlmostEqual(corrected.iloc[1], 400.0)
        self.assertAlmostEqual(corrected.iloc[2], 50.0)
        self.assertFalse(sat_flags.iloc[0])
        self.assertFalse(sat_flags.iloc[2])

    def test_dead_time_saturation_cap(self):
        # Check that DTF is capped at cap_dtf (default 0.95)
        measured = pd.Series([10.0])
        dtf = pd.Series([0.99])
        
        corrected, sat_flags = self.processor.correct_dead_time(measured, dtf)
        
        self.assertTrue(sat_flags.iloc[0])
        # Output should be measured / (1 - cap_dtf) -> 10.0 / 0.05 = 200.0
        self.assertAlmostEqual(corrected.iloc[0], 200.0)

    def test_despiking(self):
        # Create a series with a single-frame outlier positive spike
        data = pd.Series([1.0, 1.1, 10.0, 1.0, 0.9])
        cleaned = self.processor.clean_spikes(data)
        
        # The spike at index 2 (10.0) should be replaced by the rolling median (1.0)
        self.assertLess(cleaned.iloc[2], 5.0)
        self.assertEqual(cleaned.iloc[0], 1.0)
        self.assertEqual(cleaned.iloc[4], 0.9)

    def test_background_estimation(self):
        # Generate series with background drift and a flare excursion
        flux = pd.Series([1e-7] * 50 + [1e-5] * 10 + [1e-7] * 40)
        bg, sigma = self.processor.estimate_dynamic_background(flux)
        
        # Background should remain close to the 10th percentile baseline (1e-7)
        # and not be inflated significantly by the short flare spike (1e-5)
        self.assertLess(bg.max(), 5e-7)
        self.assertGreater(bg.min(), 0.9e-7)

if __name__ == "__main__":
    unittest.main()
