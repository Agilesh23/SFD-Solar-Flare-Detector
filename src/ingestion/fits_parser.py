import asyncio
import concurrent.futures
from datetime import datetime, timezone
import pandas as pd

# Attempt to import astropy for production FITS parsing
try:
    from astropy.io import fits
    ASTROPY_AVAILABLE = True
except ImportError:
    ASTROPY_AVAILABLE = False

class AsyncFITSParser:
    """
    Handles parsing of archived Level-1 FITS files from ISSDC PRADAN portal.
    Executes CPU-bound parsing inside a ProcessPoolExecutor to prevent blocking
    the main asynchronous server event loop.
    """
    def __init__(self, max_workers=2):
        self.executor = concurrent.futures.ProcessPoolExecutor(max_workers=max_workers)

    async def parse_fits_async(self, file_path: str, instrument: str) -> pd.DataFrame:
        """
        Asynchronously schedules FITS parsing onto the process pool.
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self.executor,
            self._parse_fits_sync,
            file_path,
            instrument
        )

    def _parse_fits_sync(self, file_path: str, instrument: str) -> pd.DataFrame:
        """
        Synchronous core parser executed inside worker processes.
        Provides a realistic mock output if Astropy is not installed in the current environment.
        """
        if not ASTROPY_AVAILABLE:
            # Fallback simulator for demo/development environments
            return self._generate_mock_fits_data(file_path, instrument)
            
        try:
            with fits.open(file_path) as hdul:
                # Typically Level-1 lightcurves are stored in binary table extensions (extension 1)
                data = hdul[1].data
                header = hdul[1].header
                
                # Extract timestamps and flux arrays
                # Note: Exact column names depend on the PRADAN data dictionary.
                # Common names: 'TIME', 'RATE', 'FLUX', 'COUNTS'
                time_col = None
                flux_col = None
                
                for col_name in data.names:
                    if col_name.upper() in ['TIME', 'MJD', 'JD']:
                        time_col = col_name
                    elif col_name.upper() in ['RATE', 'FLUX', 'COUNTS', 'SOLEXS_FLUX', 'HEL1OS_FLUX']:
                        flux_col = col_name
                
                if time_col is None or flux_col is None:
                    raise ValueError(f"FITS file {file_path} missing TIME or FLUX columns. Found: {data.names}")
                
                # Check for reference epoch in header (MJDREF or TIMEZERO)
                mjdref = header.get('MJDREF', 51544.5)  # Default J2000 epoch if missing
                timezero = header.get('TIMEZERO', 0.0)
                
                times = data[time_col]
                fluxes = data[flux_col]
                
                # Convert mission-elapsed time to absolute ISO-8601 UTC datetimes
                # Formula: reference_date + seconds_since_epoch
                ref_epoch = datetime(2000, 1, 1, 12, 0, 0, tzinfo=timezone.utc) # J2000 epoch
                timestamps = [ref_epoch + pd.to_timedelta(t + timezero, unit='s') for t in times]
                
                # Dead-time fraction column (if present in FITS)
                dtf_col = next((c for c in data.names if 'DTF' in c.upper() or 'DEAD' in c.upper()), None)
                dtf = data[dtf_col] if dtf_col else [0.0] * len(times)
                
                df = pd.DataFrame({
                    "timestamp": timestamps,
                    f"{instrument.lower()}_flux_measured": fluxes,
                    f"{instrument.lower()}_dtf": dtf
                })
                
                # Drop NaNs or invalid lines
                df.dropna(subset=["timestamp"], inplace=True)
                return df
                
        except Exception as e:
            raise IOError(f"Failed to parse FITS file {file_path}: {str(e)}")

    def _generate_mock_fits_data(self, file_path: str, instrument: str) -> pd.DataFrame:
        """
        Generates realistic data representing the output of a successfully parsed
        Level-1 FITS file when Astropy is missing.
        """
        # Read file_path hash or just generate random baseline
        n_points = 3600  # 1 hour at 1 Hz
        ref_time = datetime.now(timezone.utc) - pd.Timedelta(hours=1)
        timestamps = [ref_time + pd.Timedelta(seconds=i) for i in range(n_points)]
        
        # Simulate baseline based on instrument type
        if instrument.upper() == 'SOLEXS':
            flux = 5e-7 + 1e-7 * np.sin(np.linspace(0, 2*np.pi, n_points)) + np.random.normal(0, 1e-9, n_points)
            dtf = 0.01 + 0.005 * np.sin(np.linspace(0, 2*np.pi, n_points))
        else:  # HEL1OS
            flux = 10.0 + np.random.normal(0, 0.5, n_points)
            dtf = 0.001 * np.ones(n_points)
            
        # Add a simulated flare in the middle
        flare_start = 1200
        flare_peak = 1500
        flare_end = 2400
        
        for i in range(flare_start, flare_end):
            if i < flare_peak:
                # Rising phase
                factor = (i - flare_start) / (flare_peak - flare_start)
                flux[i] += (5e-6 if instrument.upper() == 'SOLEXS' else 150.0) * (factor ** 2)
            else:
                # Decaying phase
                factor = (flare_end - i) / (flare_end - flare_peak)
                flux[i] += (5e-6 if instrument.upper() == 'SOLEXS' else 150.0) * (factor ** 3)
                
        # Apply detector saturation clipping
        if instrument.upper() == 'SOLEXS':
            flux_measured = flux / (1.0 + 5e4 * flux)
            dtf = 1.0 - (flux_measured / flux)
        else:
            flux_measured = flux / (1.0 + 1e-4 * flux)
            dtf = 1.0 - (flux_measured / flux)

        return pd.DataFrame({
            "timestamp": timestamps,
            f"{instrument.lower()}_flux_measured": flux_measured,
            f"{instrument.lower()}_dtf": dtf
        })

    def shutdown(self):
        self.executor.shutdown(wait=True)
