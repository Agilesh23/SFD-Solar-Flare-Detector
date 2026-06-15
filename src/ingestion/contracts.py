from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Optional, Dict, Any

@dataclass(frozen=True)
class RawTelemetryPacket:
    """
    Standard data contract for incoming raw telemetry packets from Aditya-L1.
    Represents the telemetry ingestion boundaries.
    """
    instrument: str                  # 'SOLEXS' or 'HEL1OS'
    timestamp: datetime              # Ingest or packet-generation time in UTC
    flux_measured: Optional[float]   # Measured count rate or flux (can be None during dropouts)
    dead_time_fraction: float        # Coincidence losses multiplier [0.0 - 1.0]
    packet_id: int                   # Monotonically increasing telemetry sequence number
    status_flags: int                # Bitmask representing instrument health state

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["timestamp"] = self.timestamp.isoformat()
        return d

@dataclass(frozen=True)
class CalibratedFrame:
    """
    Standard data contract for preprocessed, calibrated, and denoised instrument readings.
    """
    instrument: str
    timestamp: datetime
    flux_measured: Optional[float]
    flux_corrected: float            # Dead-time corrected flux
    flux_clean: float                # Median filtered, de-spiked flux
    background_flux: float           # Quiet-Sun background estimate
    background_sigma: float          # Noise deviation estimate
    is_saturated: bool               # Flag indicating detector saturation
    is_interpolated: bool            # True if point was reconstructed from a gap
    quality_status: str              # 'NOMINAL', 'DEGRADED', 'INVALID'

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["timestamp"] = self.timestamp.isoformat()
        return d

@dataclass(frozen=True)
class AlignedStateVector:
    """
    Unified, resampled, and time-aligned state representing the master observatory status.
    Combines Soft and Hard X-ray channels. This acts as the inputs to nowcast/forecast engines.
    """
    timestamp: datetime
    solexs_flux: float
    solexs_bg: float
    solexs_saturated: bool
    hel1os_flux: float
    hel1os_bg: float
    hel1os_saturated: bool
    hardness_ratio: float            # Hard-to-soft flux ratio (HEL1OS / SOLEXS)
    system_status: str               # 'NOMINAL', 'DEGRADED_SOLEXS', 'DEGRADED_HEL1OS', 'CRITICAL_OFFLINE'

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["timestamp"] = self.timestamp.isoformat()
        return d
