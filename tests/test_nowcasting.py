import unittest
from datetime import datetime, timezone, timedelta
from src.nowcasting.detector import NowcastingDetector

class TestNowcasting(unittest.TestCase):
    def setUp(self):
        # Merge window = 10 seconds for testing
        self.detector = NowcastingDetector(sxr_k=3.0, hxr_k=3.0, merge_window_seconds=10)

    def test_goes_classification_mapping(self):
        # X class
        self.assertEqual(self.detector.get_goes_class(1.5e-4), "X1.5")
        # M class
        self.assertEqual(self.detector.get_goes_class(3.5e-5), "M3.5")
        # C class
        self.assertEqual(self.detector.get_goes_class(1.0e-6), "C1.0")
        # B class
        self.assertEqual(self.detector.get_goes_class(2.7e-7), "B2.7")
        # Edge cases
        self.assertEqual(self.detector.get_goes_class(0.0), "A0.0")

    def test_catalogue_merging(self):
        # 1. Simulate HXR burst
        t_start = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
        self.detector.active_hxr_event = {
            "start_time": t_start,
            "peak_time": t_start + timedelta(seconds=2),
            "peak_flux": 500.0,
            "end_time": t_start + timedelta(seconds=5)
        }
        
        # 2. Simulate SXR thermal flare starting within the merge window
        self.detector.active_sxr_event = {
            "start_time": t_start + timedelta(seconds=4),
            "peak_time": t_start + timedelta(seconds=8),
            "peak_flux": 2.5e-5, # M2.5
            "end_time": t_start + timedelta(seconds=15)
        }
        
        # 3. Call private archiver/merger representing end of SXR event
        event = self.detector._archive_and_merge_events(t_start + timedelta(seconds=15))
        
        # SXR and HXR should be merged because HXR peak (12:00:02) precedes SXR peak (12:00:08) by 6 seconds (< 10 seconds merge window)
        # The merged start time should be the earlier HXR start time (12:00:00)
        self.assertEqual(event["start_time"], t_start)
        self.assertEqual(event["peak_time"], t_start + timedelta(seconds=8))
        self.assertEqual(event["flare_class"], "M2.5")
        self.assertEqual(event["confidence"], 0.95) # Dual-channel confidence

if __name__ == "__main__":
    unittest.main()
