import numpy as np
import pandas as pd
import time
from datetime import datetime, timedelta, timezone

from ..config import AppConfig

class SolarFlareSimulator:
    """
    Simulates high-cadence (1 Hz) solar X-ray telemetry streams from Aditya-L1.
    Models physical solar physics phenomena. Configuration-driven.
    """
    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)
        config = AppConfig().ingestion
        
        # Physical constants loaded from config
        self.solexs_bg_base = config.get("solexs_bg_base", 5.0e-7)
        self.hel1os_bg_base = config.get("hel1os_bg_base", 10.0)
        self.solexs_dead_time_coef = config.get("solexs_dead_time_coef", 5.0e4)
        self.hel1os_dead_time_coef = config.get("hel1os_dead_time_coef", 1.0e-4)
        
        self.spike_prob = config.get("spike_prob", 0.0005)
        self.dropout_prob = config.get("dropout_prob", 0.01)
        self.cadence = config.get("cadence_seconds", 1.0)
        
    def _generate_flare_event(self, start_idx, length, dt_sec=1.0):
        t = np.arange(length) * dt_sec
        magnitude = self.rng.exponential(scale=5.0) + 0.1
        
        hxr_profile = np.zeros(length)
        num_peaks = self.rng.integers(1, 4)
        for _ in range(num_peaks):
            peak_pos = self.rng.uniform(0.1, 0.4) * length * dt_sec
            width = self.rng.uniform(10.0, 60.0)
            peak_amp = self.rng.uniform(10.0, 100.0) * magnitude
            hxr_profile += peak_amp * np.exp(-0.5 * ((t - peak_pos) / width) ** 2)
            
        sxr_profile = np.zeros(length)
        cooling_tau = self.rng.uniform(120.0, 480.0)
        
        current_sxr = 0.0
        for i in range(length):
            input_energy = hxr_profile[i] * 1e-9
            current_sxr += (input_energy - (current_sxr / cooling_tau)) * dt_sec
            sxr_profile[i] = current_sxr
            
        return sxr_profile, hxr_profile

    def generate_batch_dataset(self, duration_hours=24, cadence_seconds=None):
        dt = cadence_seconds or self.cadence
        n_steps = int((duration_hours * 3600) / dt)
        timestamps = [datetime.now(timezone.utc) - timedelta(seconds=(n_steps - i) * dt) for i in range(n_steps)]
        
        drift = 1.0 + 0.5 * np.sin(2 * np.pi * np.arange(n_steps) / (n_steps * 0.5))
        sxr_bg = self.solexs_bg_base * drift + self.rng.normal(0, 1e-9, n_steps)
        hxr_bg = self.hel1os_bg_base * drift + self.rng.normal(0, 0.2, n_steps)
        
        sxr_bg = np.clip(sxr_bg, 1e-9, None)
        hxr_bg = np.clip(hxr_bg, 0.1, None)
        
        true_sxr = sxr_bg.copy()
        true_hxr = hxr_bg.copy()
        
        num_flares = self.rng.poisson(lam=1.5 * duration_hours / 24.0)
        flare_starts = self.rng.integers(1000, n_steps - 3600, size=num_flares) if num_flares > 0 else []
        
        for start_idx in sorted(flare_starts):
            flare_len = self.rng.integers(1200, 3600)
            end_idx = min(start_idx + flare_len, n_steps)
            actual_len = end_idx - start_idx
            
            s_prof, h_prof = self._generate_flare_event(start_idx, actual_len, dt_sec=dt)
            true_sxr[start_idx:end_idx] += s_prof
            true_hxr[start_idx:end_idx] += h_prof
            
        sxr_spikes = self.rng.random(n_steps) < self.spike_prob
        hxr_spikes = self.rng.random(n_steps) < self.spike_prob
        
        true_sxr[sxr_spikes] += self.rng.uniform(1e-5, 5e-4, size=np.sum(sxr_spikes))
        true_hxr[hxr_spikes] += self.rng.uniform(100.0, 1000.0, size=np.sum(hxr_spikes))
        
        measured_sxr = true_sxr / (1.0 + self.solexs_dead_time_coef * true_sxr)
        measured_hxr = true_hxr / (1.0 + self.hel1os_dead_time_coef * true_hxr)
        
        sxr_dtf = 1.0 - (measured_sxr / np.clip(true_sxr, 1e-12, None))
        hxr_dtf = 1.0 - (measured_hxr / np.clip(true_hxr, 1e-12, None))
        
        dropouts = self.rng.random(n_steps) < self.dropout_prob
        
        df = pd.DataFrame({
            "timestamp": timestamps,
            "solexs_flux_true": true_sxr,
            "solexs_flux_measured": measured_sxr,
            "solexs_dtf": sxr_dtf,
            "hel1os_flux_true": true_hxr,
            "hel1os_flux_measured": measured_hxr,
            "hel1os_dtf": hxr_dtf,
        })
        
        df.loc[dropouts, ["solexs_flux_measured", "solexs_dtf", "hel1os_flux_measured", "hel1os_dtf"]] = np.nan
        return df

    def stream_live(self, cadence_seconds=None):
        dt = cadence_seconds or self.cadence
        drift_phase = 0.0
        active_flares = []
        
        while True:
            drift_phase += 0.0001
            drift = 1.0 + 0.3 * np.sin(drift_phase)
            sxr_val = self.solexs_bg_base * drift + self.rng.normal(0, 1e-10)
            hxr_val = self.hel1os_bg_base * drift + self.rng.normal(0, 0.05)
            
            if self.rng.random() < 0.0002:
                flare_len = self.rng.integers(1200, 3600)
                s_prof, h_prof = self._generate_flare_event(0, flare_len, dt_sec=dt)
                active_flares.append({
                    "sxr": s_prof,
                    "hxr": h_prof,
                    "length": flare_len,
                    "step": 0
                })
                
            for flare in list(active_flares):
                step = flare["step"]
                sxr_val += flare["sxr"][step]
                hxr_val += flare["hxr"][step]
                flare["step"] += 1
                if flare["step"] >= flare["length"]:
                    active_flares.remove(flare)
                    
            sxr_val = max(1e-9, sxr_val)
            hxr_val = max(0.1, hxr_val)
            
            if self.rng.random() < self.spike_prob:
                sxr_val += self.rng.uniform(1e-5, 5e-4)
            if self.rng.random() < self.spike_prob:
                hxr_val += self.rng.uniform(100.0, 1000.0)
                
            measured_sxr = sxr_val / (1.0 + self.solexs_dead_time_coef * sxr_val)
            measured_hxr = hxr_val / (1.0 + self.hel1os_dead_time_coef * hxr_val)
            sxr_dtf = 1.0 - (measured_sxr / sxr_val)
            hxr_dtf = 1.0 - (measured_hxr / hxr_val)
            
            is_dropout = self.rng.random() < self.dropout_prob
            
            data_point = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "solexs_flux_true": float(sxr_val),
                "solexs_flux_measured": None if is_dropout else float(measured_sxr),
                "solexs_dtf": None if is_dropout else float(sxr_dtf),
                "hel1os_flux_true": float(hxr_val),
                "hel1os_flux_measured": None if is_dropout else float(measured_hxr),
                "hel1os_dtf": None if is_dropout else float(hxr_dtf),
            }
            
            yield data_point
            time.sleep(dt)
