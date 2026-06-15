import collections
from datetime import datetime, timezone, timedelta
from typing import Dict, Optional, List
import pandas as pd
import numpy as np

from ..ingestion.contracts import CalibratedFrame, AlignedStateVector
from ..ingestion.interfaces import ITimeAligner
from ..config import AppConfig

class StreamAligner(ITimeAligner):
    """
    Stateful buffer aligner that resamples streams to a uniform 1 Hz grid,
    handling missing telemetry window bounds dynamically based on configuration.
    """
    def __init__(self, max_buffer_age_seconds: Optional[int] = None, max_gap_seconds: Optional[int] = None):
        config = AppConfig().preprocessing
        self.max_buffer_age = timedelta(seconds=max_buffer_age_seconds or config.get("bg_window_size", 7200))
        self.max_gap = timedelta(seconds=max_gap_seconds or config.get("max_gap_seconds", 15))
        self.buffers: Dict[str, collections.deque] = {
            "SOLEXS": collections.deque(),
            "HEL1OS": collections.deque()
        }

    def push_frame(self, frame: CalibratedFrame) -> None:
        inst = frame.instrument.upper()
        if inst not in self.buffers:
            return
        queue = self.buffers[inst]
        queue.append((frame.timestamp, frame))
        
        if len(queue) > 1 and queue[-1][0] < queue[-2][0]:
            sorted_queue = sorted(queue, key=lambda x: x[0])
            queue.clear()
            queue.extend(sorted_queue)
            
        latest_time = queue[-1][0]
        while queue and (latest_time - queue[0][0]) > self.max_buffer_age:
            queue.popleft()

    def _get_interpolated_value(self, queue: collections.deque, target_time: datetime) -> Optional[CalibratedFrame]:
        if not queue:
            return None
        if target_time < queue[0][0] or target_time > queue[-1][0]:
            closest = min(queue, key=lambda x: abs((x[0] - target_time).total_seconds()))
            if abs((closest[0] - target_time).total_seconds()) <= 2.0:
                return closest[1]
            return None

        before: Optional[CalibratedFrame] = None
        after: Optional[CalibratedFrame] = None
        for t, frame in queue:
            if t == target_time:
                return frame
            elif t < target_time:
                before = frame
            else:
                after = frame
                break
                
        if before and after:
            t_diff = (after.timestamp - before.timestamp).total_seconds()
            if t_diff > self.max_gap.total_seconds():
                return None
            weight = (target_time - before.timestamp).total_seconds() / t_diff
            interp_flux_measured = before.flux_measured
            if before.flux_measured is not None and after.flux_measured is not None:
                interp_flux_measured = before.flux_measured + weight * (after.flux_measured - before.flux_measured)
            interp_flux_corrected = before.flux_corrected + weight * (after.flux_corrected - before.flux_corrected)
            interp_flux_clean = before.flux_clean + weight * (after.flux_clean - before.flux_clean)
            interp_bg = before.background_flux + weight * (after.background_flux - before.background_flux)
            interp_sigma = before.background_sigma + weight * (after.background_sigma - before.background_sigma)
            
            return CalibratedFrame(
                instrument=before.instrument,
                timestamp=target_time,
                flux_measured=interp_flux_measured,
                flux_corrected=interp_flux_corrected,
                flux_clean=interp_flux_clean,
                background_flux=interp_bg,
                background_sigma=interp_sigma,
                is_saturated=before.is_saturated or after.is_saturated,
                is_interpolated=True,
                quality_status='NOMINAL'
            )
        if before and abs((target_time - before.timestamp).total_seconds()) <= 2.0:
            return before
        if after and abs((after.timestamp - target_time).total_seconds()) <= 2.0:
            return after
        return None

    def align_and_resample(self, target_time: datetime) -> Optional[AlignedStateVector]:
        solexs_frame = self._get_interpolated_value(self.buffers["SOLEXS"], target_time)
        hel1os_frame = self._get_interpolated_value(self.buffers["HEL1OS"], target_time)
        
        if solexs_frame is None and hel1os_frame is None:
            return None
            
        if solexs_frame is not None and hel1os_frame is not None:
            status = "NOMINAL"
            sxr = solexs_frame.flux_clean
            sxr_bg = solexs_frame.background_flux
            sxr_sat = solexs_frame.is_saturated
            hxr = hel1os_frame.flux_clean
            hxr_bg = hel1os_frame.background_flux
            hxr_sat = hel1os_frame.is_saturated
        elif solexs_frame is not None:
            status = "DEGRADED_HEL1OS"
            sxr = solexs_frame.flux_clean
            sxr_bg = solexs_frame.background_flux
            sxr_sat = solexs_frame.is_saturated
            hxr = 0.0
            hxr_bg = 0.0
            hxr_sat = False
        else:
            status = "DEGRADED_SOLEXS"
            sxr = 1e-9
            sxr_bg = 1e-9
            sxr_sat = False
            hxr = hel1os_frame.flux_clean
            hxr_bg = hel1os_frame.background_flux
            hxr_sat = hel1os_frame.is_saturated
            
        denom = max(1e-12, sxr)
        hardness_ratio = float(hxr / denom)
        
        return AlignedStateVector(
            timestamp=target_time,
            solexs_flux=sxr,
            solexs_bg=sxr_bg,
            solexs_saturated=sxr_sat,
            hel1os_flux=hxr,
            hel1os_bg=hxr_bg,
            hel1os_saturated=hxr_sat,
            hardness_ratio=hardness_ratio,
            system_status=status
        )
