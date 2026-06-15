from abc import ABC, abstractmethod
from datetime import datetime
from typing import AsyncGenerator, List, Optional
import pandas as pd
from .contracts import RawTelemetryPacket, AlignedStateVector, CalibratedFrame

class ITelemetrySource(ABC):
    """
    Interface for data acquisition. Supports both streaming (hot path)
    and batch/replay (cold path) operations.
    """
    @abstractmethod
    async def start_stream(self) -> AsyncGenerator[RawTelemetryPacket, None]:
        """
        Initializes and yields a real-time stream of raw telemetry packets.
        """
        pass

    @abstractmethod
    async def load_historical_range(self, start_time: datetime, end_time: datetime) -> List[RawTelemetryPacket]:
        """
        Loads historical telemetry packets from archive (e.g. database or FITS file).
        """
        pass

class IDataSink(ABC):
    """
    Interface for storing processed results and flare catalog metadata.
    """
    @abstractmethod
    async def write_calibrated_frame(self, frame: CalibratedFrame) -> None:
        """
        Persists a single calibrated instrument frame.
        """
        pass

    @abstractmethod
    async def write_aligned_state(self, state: AlignedStateVector) -> None:
        """
        Persists a unified aligned state vector.
        """
        pass

    @abstractmethod
    async def get_recent_history(self, duration_seconds: int) -> pd.DataFrame:
        """
        Retrieves recent aligned states for rolling sliding-window evaluations.
        """
        pass

class ITimeAligner(ABC):
    """
    Interface for synchronizing and aligning multiple asynchronous streams.
    """
    @abstractmethod
    def push_frame(self, frame: CalibratedFrame) -> None:
        """
        Feeds a newly processed frame into the alignment buffers.
        """
        pass

    @abstractmethod
    def align_and_resample(self, target_time: datetime) -> Optional[AlignedStateVector]:
        """
        Retrieves the synchronized state vector aligned to the target timestamp,
        performing interpolation or handling missing streams as necessary.
        """
        pass
