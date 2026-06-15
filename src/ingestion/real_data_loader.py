import os
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from astropy.io import fits

def load_solexs_data(file_path: str, scale_factor: float = 1e-9) -> pd.DataFrame:
    """
    Parses SoLEXS lightcurve file (.lc.gz) and returns a DataFrame with:
    - timestamp: UTC datetime objects
    - solexs_flux_measured: scaled counts to physical GOES-equivalent flux
    - solexs_dtf: 0.0
    """
    print(f"Loading SoLEXS data from: {file_path}")
    with fits.open(file_path) as hdul:
        data = hdul[1].data
        times = np.array(data['TIME'], dtype=float)
        counts = np.array(data['COUNTS'], dtype=float)
    
    # Filter out NaNs in time or counts
    mask = (~np.isnan(times)) & (~np.isnan(counts))
    times = times[mask]
    counts = counts[mask]
    
    timestamps = [datetime.fromtimestamp(t, timezone.utc) for t in times]
    fluxes = counts * scale_factor
    
    df = pd.DataFrame({
        "timestamp": timestamps,
        "solexs_flux_measured": fluxes,
        "solexs_dtf": [0.0] * len(timestamps)
    })
    
    df.dropna(subset=["timestamp"], inplace=True)
    df.sort_values(by="timestamp", inplace=True)
    print(f"Loaded {len(df)} valid SoLEXS records.")
    return df

def load_hel1os_data(file_paths: list, extension_idx: int = 5) -> pd.DataFrame:
    """
    Parses multiple HEL1OS lightcurve FITS files (e.g. 00h and 12h halves) and returns a merged DataFrame with:
    - timestamp: UTC datetime objects
    - hel1os_flux_measured: raw count rates (CTR)
    - hel1os_dtf: 0.0
    """
    all_dfs = []
    for fp in file_paths:
        print(f"Loading HEL1OS data from: {fp}")
        with fits.open(fp) as hdul:
            data = hdul[extension_idx].data
            isot_times = data['ISOT']
            ctr = np.array(data['CTR'], dtype=float)
            
            # Filter out NaNs and parse ISO strings
            timestamps = []
            valid_indices = []
            for idx, isot in enumerate(isot_times):
                if pd.isna(isot) or np.isnan(ctr[idx]):
                    continue
                try:
                    dt = datetime.fromisoformat(isot).replace(tzinfo=timezone.utc)
                    timestamps.append(dt)
                    valid_indices.append(idx)
                except Exception:
                    pass
            
            ctr_valid = ctr[valid_indices]
            
            df = pd.DataFrame({
                "timestamp": timestamps,
                "hel1os_flux_measured": ctr_valid,
                "hel1os_dtf": [0.0] * len(timestamps)
            })
            all_dfs.append(df)
            
    merged_df = pd.concat(all_dfs, ignore_index=True)
    merged_df.dropna(subset=["timestamp"], inplace=True)
    merged_df.sort_values(by="timestamp", inplace=True)
    merged_df.drop_duplicates(subset=["timestamp"], inplace=True)
    print(f"Loaded {len(merged_df)} unique valid HEL1OS records.")
    return merged_df
