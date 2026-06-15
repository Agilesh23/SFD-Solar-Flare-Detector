from datetime import datetime, timezone, timedelta
from typing import Dict, Any, Optional, List, Tuple
import pandas as pd
import numpy as np

from ..config import AppConfig

class NowcastingDetector:
    """
    Real-time nowcasting engine.
    Detects ongoing flare events, calculates physical GOES classifications,
    and merges multi-instrument (SoLEXS/HEL1OS) detections. Configuration-driven.
    """
    def __init__(self, sxr_k=None, hxr_k=None, merge_window_seconds=None):
        config = AppConfig().nowcasting
        self.sxr_k = sxr_k or config.get("sxr_k", 5.0)
        self.hxr_k = hxr_k or config.get("hxr_k", 6.0)
        self.merge_window = timedelta(seconds=merge_window_seconds or config.get("merge_window_seconds", 1800))
        
        self.active_sxr_event: Optional[Dict[str, Any]] = None
        self.active_hxr_event: Optional[Dict[str, Any]] = None
        self.pending_events: List[Dict[str, Any]] = []
        self._neupert_integral = 0.0

    def compute_neupert_index(self, hxr_flux: float, hxr_bg: float, dt: float = 1.0) -> float:
        self._neupert_integral += max(0.0, hxr_flux - hxr_bg) * dt
        return self._neupert_integral

    def get_goes_class(self, peak_flux: float) -> str:
        if peak_flux <= 0:
            return "A0.0"
        log_val = np.log10(peak_flux)
        if log_val >= -4.0:
            prefix = "X"
            subclass = peak_flux / 1e-4
        elif log_val >= -5.0:
            prefix = "M"
            subclass = peak_flux / 1e-5
        elif log_val >= -6.0:
            prefix = "C"
            subclass = peak_flux / 1e-6
        elif log_val >= -7.0:
            prefix = "B"
            subclass = peak_flux / 1e-7
        else:
            prefix = "A"
            subclass = peak_flux / 1e-8
        return f"{prefix}{subclass:.1f}"

    def process_data_point(self, row: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], bool]:
        timestamp = pd.to_datetime(row["timestamp"])
        if isinstance(timestamp, pd.Timestamp):
            timestamp = timestamp.to_pydatetime()
            
        alert_triggered = False
        new_event = None
        
        sxr_flux = row["solexs_flux"]
        sxr_bg = row["solexs_bg"]
        sxr_sigma = row.get("solexs_bg_sigma", sxr_bg * 0.05)
        
        hxr_flux = row["hel1os_flux"]
        hxr_bg = row["hel1os_bg"]
        hxr_sigma = row.get("hel1os_bg_sigma", hxr_bg * 0.05)
        
        sxr_threshold = sxr_bg + self.sxr_k * sxr_sigma
        is_sxr_above = sxr_flux > sxr_threshold
        
        if is_sxr_above:
            if self.active_sxr_event is None:
                self.active_sxr_event = {
                    "start_time": timestamp,
                    "peak_time": timestamp,
                    "peak_flux": sxr_flux,
                    "end_time": None
                }
                self._neupert_integral = 0.0
                alert_triggered = True
            else:
                if sxr_flux > self.active_sxr_event["peak_flux"]:
                    self.active_sxr_event["peak_flux"] = sxr_flux
                    self.active_sxr_event["peak_time"] = timestamp
        else:
            if self.active_sxr_event is not None:
                self.active_sxr_event["end_time"] = timestamp
                new_event = self._archive_and_merge_events(timestamp)
                self.active_sxr_event = None

        hxr_threshold = hxr_bg + self.hxr_k * hxr_sigma
        is_hxr_above = hxr_flux > hxr_threshold
        
        if is_hxr_above:
            if self.active_hxr_event is None:
                self.active_hxr_event = {
                    "start_time": timestamp,
                    "peak_time": timestamp,
                    "peak_flux": hxr_flux,
                    "end_time": None
                }
                alert_triggered = True
            else:
                if hxr_flux > self.active_hxr_event["peak_flux"]:
                    self.active_hxr_event["peak_flux"] = hxr_flux
                    self.active_hxr_event["peak_time"] = timestamp
        else:
            if self.active_hxr_event is not None:
                self.active_hxr_event["end_time"] = timestamp
                
        if self.active_hxr_event is not None and self.active_hxr_event["end_time"] is not None:
            if (timestamp - self.active_hxr_event["end_time"]) > self.merge_window:
                self.active_hxr_event = None

        return new_event, alert_triggered or (self.active_sxr_event is not None)

    def _archive_and_merge_events(self, current_time: datetime) -> Dict[str, Any]:
        sxr = self.active_sxr_event
        hxr = self.active_hxr_event
        merged_start = sxr["start_time"]
        confidence = 0.70
        hxr_sxr_peak_offset_seconds = None
        hxr_peak_flux = 0.0
        hxr_peak_time = None
        
        if hxr is not None:
            time_offset = sxr["peak_time"] - hxr["peak_time"]
            if timedelta(seconds=0) <= time_offset <= self.merge_window:
                merged_start = min(sxr["start_time"], hxr["start_time"])
                confidence = 0.95
                hxr_sxr_peak_offset_seconds = time_offset.total_seconds()
                hxr_peak_flux = hxr["peak_flux"]
                hxr_peak_time = hxr["peak_time"].isoformat()
                self.active_hxr_event = None
                
        peak_flux = sxr["peak_flux"]
        flare_class = self.get_goes_class(peak_flux)
        
        return {
            "start_time": merged_start,
            "peak_time": sxr["peak_time"],
            "end_time": sxr["end_time"],
            "peak_flux": peak_flux,
            "flare_class": flare_class,
            "confidence": confidence,
            "hxr_sxr_peak_offset_seconds": hxr_sxr_peak_offset_seconds,
            "hxr_peak_flux": hxr_peak_flux,
            "hxr_peak_time": hxr_peak_time
        }
