import unittest
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch
import pandas as pd

from src.ingestion.fits_parser import AdityadL1FitsParser

class TestFitsParser(unittest.TestCase):
    def test_iter_rows_speed_multiplier_invalid(self):
        parser = AdityadL1FitsParser(".", ".")
        # Create minimal DataFrame with required columns
        columns = [
            "timestamp", "solexs_counts", "hel1os_flux", 
            "hel1os_20_40", "hel1os_40_60", "hel1os_60_80", "hel1os_80_150"
        ]
        timestamps = [
            datetime(2026, 6, 12, 0, 0, i, tzinfo=timezone.utc) for i in range(3)
        ]
        df = pd.DataFrame({
            "timestamp": timestamps,
            "solexs_counts": [1.0, 1.1, 1.2],
            "hel1os_flux": [10.0, 10.5, 11.0],
            "hel1os_20_40": [2.0, 2.1, 2.2],
            "hel1os_40_60": [3.0, 3.1, 3.2],
            "hel1os_60_80": [4.0, 4.1, 4.2],
            "hel1os_80_150": [1.0, 1.2, 1.4]
        })
        
        # Test speed_multiplier=0.0 raises ValueError
        with self.assertRaises(ValueError):
            # We must consume the generator to trigger the execution/exception
            list(parser.iter_rows(df, speed_multiplier=0.0))
            
        # Test speed_multiplier < 0 raises ValueError
        with self.assertRaises(ValueError):
            list(parser.iter_rows(df, speed_multiplier=-1.5))

    def test_load_day_time_filter(self):
        parser = AdityadL1FitsParser(".", ".")
        
        # Create 10-row mock dataframes spanning 2026-06-12T00:00:00Z to 2026-06-12T00:00:09Z
        timestamps = [
            datetime(2026, 6, 12, 0, 0, i, tzinfo=timezone.utc) for i in range(10)
        ]
        mock_solexs = pd.DataFrame({
            "timestamp": timestamps,
            "solexs_counts": [100.0 + i for i in range(10)]
        })
        mock_hel1os = pd.DataFrame({
            "timestamp": timestamps,
            "hel1os_flux": [10.0 + i for i in range(10)],
            "hel1os_20_40": [2.0 + i for i in range(10)],
            "hel1os_40_60": [3.0 + i for i in range(10)],
            "hel1os_60_80": [4.0 + i for i in range(10)],
            "hel1os_80_150": [1.0 + i for i in range(10)]
        })
        
        # Monkeypatch/mock parsing functions
        parser.parse_solexs_file = MagicMock(return_value=mock_solexs)
        parser.parse_hel1os_file = MagicMock(return_value=mock_hel1os)
        
        start_filter = datetime(2026, 6, 12, 0, 0, 3, tzinfo=timezone.utc)
        end_filter = datetime(2026, 6, 12, 0, 0, 6, tzinfo=timezone.utc)
        
        # Call load_day with the start/end window filters
        res = parser.load_day(
            solexs_files=["dummy_solexs"], 
            hel1os_files=["dummy_hel1os"], 
            start_time=start_filter, 
            end_time=end_filter
        )
        
        # The window includes indices 3, 4, 5, 6 (4 rows total)
        self.assertLessEqual(len(res), 4)
        self.assertTrue((res["timestamp"] >= start_filter).all())
        self.assertTrue((res["timestamp"] <= end_filter).all())
        
        # Verify columns exist
        expected_cols = [
            "timestamp", "solexs_counts", "hel1os_flux", 
            "hel1os_20_40", "hel1os_40_60", "hel1os_60_80", "hel1os_80_150"
        ]
        self.assertEqual(list(res.columns), expected_cols)

if __name__ == "__main__":
    unittest.main()
