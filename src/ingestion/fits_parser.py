import os
import numpy as np
import glob
import time
import logging
from datetime import datetime, timezone
from typing import Dict, List, Optional
import pandas as pd
from astropy.io import fits
from astropy.time import Time

logger = logging.getLogger("FitsParser")

class AdityadL1FitsParser:
    def __init__(self, solexs_dir: str, hel1os_dir: str):
        self.solexs_dir = solexs_dir
        self.hel1os_dir = hel1os_dir
        self.current_speed = 1.0

    def scan_and_sort_files(self) -> Dict[str, List[str]]:
        solexs_pattern = os.path.join(self.solexs_dir, "*.lc.gz")
        hel1os_pattern = os.path.join(self.hel1os_dir, "*.fits")
        
        solexs_files = glob.glob(solexs_pattern)
        hel1os_files = glob.glob(hel1os_pattern)
        
        solexs_files = [os.path.abspath(f) for f in solexs_files]
        hel1os_files = [os.path.abspath(f) for f in hel1os_files]
        
        def get_sort_key(filepath):
            try:
                with fits.open(filepath) as hdul:
                    header = hdul[0].header
                    val = header.get("ISOSTART") or header.get("OBS_DATE")
                    if val:
                        return val
            except Exception:
                pass
            return os.path.basename(filepath)
            
        solexs_sorted = sorted(solexs_files, key=get_sort_key)
        hel1os_sorted = sorted(hel1os_files, key=get_sort_key)
        
        return {
            "solexs": solexs_sorted,
            "hel1os": hel1os_sorted
        }

    def parse_solexs_file(self, filepath: str) -> pd.DataFrame:
        with fits.open(filepath) as hdul:
            header = hdul[1].header
            data = hdul[1].data
            
            timzero = float(header.get("TIMZERO", 0.0))
            mjdrefi = float(header.get("MJDREFI", 0.0))
            mjdreff = float(header.get("MJDREFF", 0.0))
            mjd_ref = mjdrefi + mjdreff
            
            times = data["TIME"]
            counts = data["COUNTS"]
            
            times = times.astype(times.dtype.newbyteorder('='), copy=False)
            counts = counts.astype(counts.dtype.newbyteorder('='), copy=False)
            
            df = pd.DataFrame({
                "time": times,
                "solexs_counts": counts
            })
            df = df.dropna(subset=["solexs_counts"])
            df["solexs_counts"] = df["solexs_counts"].astype("float64")
            
            time_offset_days = (timzero + df["time"].values) / 86400.0
            mjd_array = mjd_ref + time_offset_days
            df["timestamp"] = Time(mjd_array, format='mjd', scale='utc').to_datetime(timezone=timezone.utc)
            
            return df[["timestamp", "solexs_counts"]]

    def parse_hel1os_file(self, filepath: str, start_time: Optional[datetime] = None, end_time: Optional[datetime] = None) -> pd.DataFrame:
        with fits.open(filepath) as hdul:
            bands = {}
            if len(hdul) < 6:
                return pd.DataFrame(columns=["timestamp", 'hel1os_flux', 'hel1os_20_40', 'hel1os_40_60', 'hel1os_60_80', 'hel1os_80_150'])
            
            # Index 5 is broadband HDU (hel1os_flux)
            broadband_hdu = hdul[5]
            
            # Parse the broadband HDU first
            data = broadband_hdu.data
            isot = data["ISOT"]
            if hasattr(isot[0], 'decode'):
                isot = np.array([s.decode('utf-8').strip() for s in isot])
            else:
                isot = np.array([str(s).strip() for s in isot])
            ctr = data["CTR"]
            ctr = ctr.astype(ctr.dtype.newbyteorder('='), copy=False)
            
            df_band = pd.DataFrame({
                "timestamp": pd.to_datetime(isot, utc=True),
                "val": pd.to_numeric(ctr, errors='coerce').astype('float64')
            })
            
            # Apply time filter immediately
            if start_time is not None:
                st = pd.Timestamp(start_time, tz='UTC') if start_time.tzinfo is None else pd.Timestamp(start_time).tz_convert('UTC')
                df_band = df_band[df_band["timestamp"] >= st]
            if end_time is not None:
                et = pd.Timestamp(end_time, tz='UTC') if end_time.tzinfo is None else pd.Timestamp(end_time).tz_convert('UTC')
                df_band = df_band[df_band["timestamp"] <= et]
            logger.debug("HEL1OS band after time filter: %d rows", len(df_band))
                
            # Get min/max index
            if not df_band.empty:
                start_idx = int(df_band.index.min())
                end_idx = int(df_band.index.max()) + 1
            else:
                start_idx = 0
                end_idx = 0
                
            valid_isot = set(df_band["timestamp"])
            
            bands['hel1os_flux'] = df_band.rename(columns={"val": 'hel1os_flux'})
            
            # Other HDUs mapped by index
            other_mappings = {
                1: 'hel1os_20_40',
                2: 'hel1os_40_60',
                3: 'hel1os_60_80',
                4: 'hel1os_80_150'
            }
            
            for idx, col_name in other_mappings.items():
                hdu = hdul[idx]
                data = hdu.data
                
                # Slice raw data arrays using start_idx and end_idx
                isot = data["ISOT"][start_idx:end_idx]
                ctr = data["CTR"][start_idx:end_idx]
                
                # Decode byte strings
                if len(isot) > 0 and hasattr(isot[0], 'decode'):
                    isot = np.array([s.decode('utf-8').strip() for s in isot])
                else:
                    isot = np.array([str(s).strip() for s in isot])
                    
                ctr = ctr.astype(ctr.dtype.newbyteorder('='), copy=False)
                
                # Specifically: mask using valid_isot
                mask = pd.to_datetime(isot, utc=True).isin(valid_isot)
                mask_np = np.array(mask)
                isot = isot[mask_np]
                ctr = ctr[mask_np]
                
                df_band = pd.DataFrame({
                    "timestamp": pd.to_datetime(isot, utc=True),
                    "val": pd.to_numeric(ctr, errors='coerce').astype('float64')
                })
                
                logger.debug("HEL1OS band after time filter: %d rows", len(df_band))
                
                df_band = df_band.rename(columns={"val": col_name})
                bands[col_name] = df_band
                
            if not bands:
                return pd.DataFrame(columns=["timestamp", 'hel1os_flux', 'hel1os_20_40', 'hel1os_40_60', 'hel1os_60_80', 'hel1os_80_150'])
            
            all_bands = []
            for col_name, df_band in bands.items():
                df_band = df_band.rename(columns={col_name: "val"})
                df_band["band"] = col_name
                all_bands.append(df_band)
            combined = pd.concat(all_bands, ignore_index=True)
            merged_df = combined.pivot_table(index="timestamp", columns="band", values="val", aggfunc="first").reset_index()
            merged_df.columns.name = None
            # Ensure all expected columns exist
            for col in ['hel1os_flux', 'hel1os_20_40', 'hel1os_40_60', 'hel1os_60_80', 'hel1os_80_150']:
                if col not in merged_df.columns:
                    merged_df[col] = np.nan
            return merged_df

    def load_day(self, solexs_files: List[str], hel1os_files: List[str], start_time: Optional[datetime] = None, end_time: Optional[datetime] = None) -> pd.DataFrame:
        logger.info(f"Parsing {len(solexs_files)} SoLEXS file(s)...")
        solexs_dfs = []
        for f in solexs_files:
            logger.info(f"Parsing SoLEXS file: {os.path.basename(f)}")
            solexs_dfs.append(self.parse_solexs_file(f))
        if solexs_dfs:
            df_solexs = pd.concat(solexs_dfs, ignore_index=True).sort_values("timestamp")
        else:
            df_solexs = pd.DataFrame(columns=["timestamp", "solexs_counts"])
        logger.info(f"SoLEXS parsed: {len(df_solexs)} rows")
            
        logger.info(f"Parsing {len(hel1os_files)} HEL1OS file(s)...")
        hel1os_dfs = []
        for f in hel1os_files:
            logger.info(f"Parsing HEL1OS file: {os.path.basename(f)}")
            hel1os_dfs.append(self.parse_hel1os_file(f, start_time=start_time, end_time=end_time))
        if hel1os_dfs:
            df_hel1os = pd.concat(hel1os_dfs, ignore_index=True).sort_values("timestamp")
        else:
            df_hel1os = pd.DataFrame(columns=["timestamp", "hel1os_flux", "hel1os_20_40", "hel1os_40_60", "hel1os_60_80", "hel1os_80_150"])
        logger.info(f"HEL1OS parsed: {len(df_hel1os)} rows")
        # Apply time filter to source data first, then build a smaller grid
        if start_time is not None:
            df_solexs = df_solexs[df_solexs["timestamp"] >= start_time]
            df_hel1os = df_hel1os[df_hel1os["timestamp"] >= start_time]
        if end_time is not None:
            df_solexs = df_solexs[df_solexs["timestamp"] <= end_time]
            df_hel1os = df_hel1os[df_hel1os["timestamp"] <= end_time]
        logger.info(f"After time filter — SoLEXS: {len(df_solexs)} rows, HEL1OS: {len(df_hel1os)} rows")
            
        if not df_solexs.empty and not df_hel1os.empty:
            min_time = min(df_solexs['timestamp'].min(), df_hel1os['timestamp'].min())
            max_time = max(df_solexs['timestamp'].max(), df_hel1os['timestamp'].max())
        elif not df_solexs.empty:
            min_time = df_solexs['timestamp'].min()
            max_time = df_solexs['timestamp'].max()
        elif not df_hel1os.empty:
            min_time = df_hel1os['timestamp'].min()
            max_time = df_hel1os['timestamp'].max()
        else:
            logger.info("Grid merge complete: 0 rows. Starting playback.")
            return pd.DataFrame(columns=["timestamp", "solexs_counts", "hel1os_flux", "hel1os_20_40", "hel1os_40_60", "hel1os_60_80", "hel1os_80_150"])
            
        grid = pd.date_range(start=min_time, end=max_time, freq='1s', tz=timezone.utc)
        grid_df = pd.DataFrame({"timestamp": grid}).sort_values("timestamp")
        
        merged = pd.merge_asof(grid_df, df_solexs, on="timestamp", tolerance=pd.Timedelta("2s"), direction="backward")
        merged = pd.merge_asof(merged, df_hel1os, on="timestamp", tolerance=pd.Timedelta("2s"), direction="backward")
        
        cols_to_fill = ["solexs_counts", "hel1os_flux", "hel1os_20_40", "hel1os_40_60", "hel1os_60_80", "hel1os_80_150"]
        merged[cols_to_fill] = merged[cols_to_fill].ffill(limit=10).bfill(limit=10)
        
        logger.info(f"Grid merge complete: {len(merged)} rows. Starting playback.")
        return merged[["timestamp"] + cols_to_fill]

    def iter_rows(self, df: pd.DataFrame, speed_multiplier: float = 1.0):
        if speed_multiplier <= 0:
            raise ValueError("speed_multiplier must be greater than 0")
        self.current_speed = speed_multiplier
        
        for _, row in df.iterrows():
            if self.current_speed <= 0:
                raise ValueError("speed_multiplier must be greater than 0")
            row_dict = row.to_dict()
            row_dict["source"] = "real"
            yield row_dict
            
            # Read self.current_speed on every iteration (for sleep interval)
            time.sleep(1.0 / self.current_speed)
