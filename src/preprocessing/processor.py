import numpy as np
import pandas as pd
import logging
from typing import Dict, Any, Tuple, Optional

from ..config import AppConfig
from .physics import SolarPhysicsSolver

logger = logging.getLogger("TelemetryProcessor")

class TelemetryProcessor:
    """
    Performs physical data cleaning, calibration, and physical spectrum solving.
    Cleans cosmic-ray spikes, corrects for detector dead-time, estimates baseline
    backgrounds, and solves for plasma temperature and physical GOES-equivalent flux.
    """
    def __init__(self, spike_window: Optional[int] = None, 
                 spike_threshold: Optional[float] = None, 
                 bg_window_size: Optional[int] = None, 
                 cap_dtf: Optional[float] = None):
        config = AppConfig().preprocessing
        self.spike_window = spike_window or config.get("spike_window", 5)
        self.spike_threshold = spike_threshold or config.get("spike_threshold", 5.0)
        self.bg_window_size = bg_window_size or config.get("bg_window_size", 7200)
        self.cap_dtf = cap_dtf or config.get("cap_dtf", 0.95)
        
        self.physics_solver = SolarPhysicsSolver()

    def clean_spikes(self, series: pd.Series) -> pd.Series:
        if len(series) < self.spike_window:
            return series.copy()
        rolling_median = series.rolling(window=self.spike_window, center=True, min_periods=1).median()
        rolling_mad = (series - rolling_median).abs().rolling(window=self.spike_window, center=True, min_periods=1).median()
        rolling_mad = np.clip(rolling_mad, 1e-12, None)
        z_scores = (series - rolling_median) / (1.4826 * rolling_mad)
        cleaned = series.copy()
        is_spike = (z_scores > self.spike_threshold) & (series > rolling_median)
        cleaned[is_spike] = rolling_median[is_spike]
        return cleaned

    def correct_dead_time(self, flux_measured: pd.Series, dtf: pd.Series) -> Tuple[pd.Series, pd.Series]:
        dtf_clean = dtf.fillna(0.0).clip(lower=0.0, upper=1.0)
        is_saturated = dtf_clean >= self.cap_dtf
        dtf_capped = dtf_clean.clip(upper=self.cap_dtf)
        corrected_flux = flux_measured.fillna(0.0) / (1.0 - dtf_capped)
        corrected_flux[is_saturated] = flux_measured[is_saturated] / (1.0 - self.cap_dtf)
        return corrected_flux, is_saturated

    def estimate_dynamic_background(self, flux: pd.Series) -> Tuple[pd.Series, pd.Series]:
        if len(flux) < 10:
            return flux.copy(), pd.Series(0.0, index=flux.index)
        bg_flux = flux.rolling(window=self.bg_window_size, min_periods=60).quantile(0.10)
        bg_flux = bg_flux.ffill().bfill()
        
        deviation = (flux - bg_flux).abs()
        is_quiet = deviation < (bg_flux * 0.2)
        
        quiet_flux = flux.copy()
        quiet_flux[~is_quiet] = np.nan
        
        bg_sigma = quiet_flux.rolling(window=self.bg_window_size, min_periods=30).std()
        bg_sigma = bg_sigma.ffill().bfill().fillna(flux.std() * 0.05)
        
        return bg_flux, bg_sigma

    def process_telemetry_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        out_df = df.copy()
        
        # 1. Linearly interpolate missing segments up to max gap limits
        columns_to_interpolate = [
            "solexs_flux_measured", "solexs_dtf",
            "solexs_low_measured", "solexs_low_dtf",
            "solexs_high_measured", "solexs_high_dtf",
            "hel1os_flux_measured", "hel1os_dtf"
        ]
        for col in columns_to_interpolate:
            if col in out_df.columns:
                out_df[col] = pd.to_numeric(out_df[col], errors="coerce").interpolate(method="linear", limit=10)
                
        # 2. Process Soft X-Ray (SXR) data
        has_dual_band = ("solexs_low_measured" in out_df.columns and 
                         "solexs_high_measured" in out_df.columns)
        
        if has_dual_band:
            # Dual-band processing path
            low_dtf = out_df["solexs_low_dtf"] if "solexs_low_dtf" in out_df.columns else pd.Series(0.0, index=out_df.index)
            high_dtf = out_df["solexs_high_dtf"] if "solexs_high_dtf" in out_df.columns else pd.Series(0.0, index=out_df.index)
            
            low_corr, low_sat = self.correct_dead_time(out_df["solexs_low_measured"], low_dtf)
            high_corr, high_sat = self.correct_dead_time(out_df["solexs_high_measured"], high_dtf)
            
            out_df["solexs_low_corrected"] = low_corr
            out_df["solexs_high_corrected"] = high_corr
            out_df["solexs_saturated"] = low_sat | high_sat
            
            low_clean = self.clean_spikes(low_corr)
            high_clean = self.clean_spikes(high_corr)
            
            out_df["solexs_low_clean"] = low_clean
            out_df["solexs_high_clean"] = high_clean
            
            # Apply SXR physics solver to calculate temperature, emission measure, and physical GOES flux
            temps_mk = []
            ems = []
            goes_fluxes = []
            
            for l_val, h_val in zip(low_clean.values, high_clean.values):
                t_mk, em, g_flux = self.physics_solver.process_dual_band(l_val, h_val)
                temps_mk.append(t_mk)
                ems.append(em)
                goes_fluxes.append(g_flux)
                
            out_df["solexs_temp"] = temps_mk
            out_df["solexs_em"] = ems
            out_df["solexs_flux_clean"] = goes_fluxes
            
            # Calculate dynamic quiet-Sun background on the solved physical GOES flux
            bg, sigma = self.estimate_dynamic_background(out_df["solexs_flux_clean"])
            out_df["solexs_bg_flux"] = bg
            out_df["solexs_bg_sigma"] = sigma
            
        elif "solexs_flux_measured" in out_df.columns:
            # Fallback single-channel processing path for backward compatibility
            dtf = out_df["solexs_dtf"] if "solexs_dtf" in out_df.columns else pd.Series(0.0, index=out_df.index)
            corrected, sat_flags = self.correct_dead_time(out_df["solexs_flux_measured"], dtf)
            out_df["solexs_flux_corrected"] = corrected
            out_df["solexs_saturated"] = sat_flags
            out_df["solexs_flux_clean"] = self.clean_spikes(corrected)
            
            bg, sigma = self.estimate_dynamic_background(out_df["solexs_flux_clean"])
            out_df["solexs_bg_flux"] = bg
            out_df["solexs_bg_sigma"] = sigma
            
            # Fallback plasma parameters
            out_df["solexs_temp"] = 2.0  # nominal baseline Temperature
            out_df["solexs_em"] = 1e48  # nominal baseline emission measure

        # 3. Process Hard X-Ray (HXR) data
        if "hel1os_flux_measured" in out_df.columns:
            hxr_dtf = out_df["hel1os_dtf"] if "hel1os_dtf" in out_df.columns else pd.Series(0.0, index=out_df.index)
            corrected, sat_flags = self.correct_dead_time(out_df["hel1os_flux_measured"], hxr_dtf)
            out_df["hel1os_flux_corrected"] = corrected
            out_df["hel1os_saturated"] = sat_flags
            out_df["hel1os_flux_clean"] = self.clean_spikes(corrected)
            
            bg, sigma = self.estimate_dynamic_background(out_df["hel1os_flux_clean"])
            out_df["hel1os_bg_flux"] = bg
            out_df["hel1os_bg_sigma"] = sigma

        # 4. Determine Data Quality Status Flags
        system_status = []
        for idx in range(len(out_df)):
            is_dropout = False
            is_saturated = False
            
            if has_dual_band:
                is_dropout = (pd.isna(out_df.iloc[idx].get("solexs_low_measured")) or 
                              pd.isna(out_df.iloc[idx].get("solexs_high_measured")))
                is_saturated = bool(out_df.iloc[idx].get("solexs_saturated", False))
            elif "solexs_flux_measured" in out_df.columns:
                is_dropout = pd.isna(out_df.iloc[idx].get("solexs_flux_measured"))
                is_saturated = bool(out_df.iloc[idx].get("solexs_saturated", False))
                
            hxr_dropout = pd.isna(out_df.iloc[idx].get("hel1os_flux_measured")) if "hel1os_flux_measured" in out_df.columns else True
            hxr_saturated = bool(out_df.iloc[idx].get("hel1os_saturated", False)) if "hel1os_flux_measured" in out_df.columns else False
            
            if is_dropout and hxr_dropout:
                system_status.append("CRITICAL_DATA_GAP")
            elif is_dropout:
                system_status.append("DEGRADED_SOLEXS")
            elif hxr_dropout:
                system_status.append("DEGRADED_HEL1OS")
            elif is_saturated or hxr_saturated:
                system_status.append("CRITICAL_SATURATION")
            else:
                system_status.append("NOMINAL")
                
        out_df["system_status"] = system_status
        return out_df
