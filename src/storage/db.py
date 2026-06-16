import sqlite3
import pandas as pd
import time
from datetime import datetime, timezone, timedelta
import collections
from typing import List, Optional, Dict, Any

from ..ingestion.contracts import AlignedStateVector
from ..config import AppConfig
from ..logging_config import MetricsRegistry

class SolarFlareDatabase:
    """
    Manages the storage engine for the Solar Flare Intelligence Platform.
    Utilizes SQLite to emulate a production TimescaleDB time-series archive
    and a master flare catalogue. Configuration-driven.
    """
    def __init__(self, db_path: Optional[str] = None):
        config = AppConfig().storage
        self.db_path = db_path or config.get("db_path", "solar_flare_data.db")
        self.initialize_db()

    def get_connection(self):
        # Configure busy timeout to prevent concurrent access locking
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def initialize_db(self):
        with self.get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS aligned_telemetry (
                    timestamp TEXT PRIMARY KEY,
                    solexs_flux REAL NOT NULL,
                    solexs_bg REAL NOT NULL,
                    solexs_saturated INTEGER NOT NULL,
                    hel1os_flux REAL NOT NULL,
                    hel1os_bg REAL NOT NULL,
                    hel1os_saturated INTEGER NOT NULL,
                    hardness_ratio REAL NOT NULL,
                    system_status TEXT NOT NULL
                );
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS flare_catalog (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    start_time TEXT NOT NULL,
                    peak_time TEXT NOT NULL,
                    end_time TEXT NOT NULL,
                    peak_flux REAL NOT NULL,
                    flare_class TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    temperature_mk REAL DEFAULT NULL,
                    emission_measure REAL DEFAULT NULL,
                    hardness_ratio REAL DEFAULT NULL,
                    hxr_peak_flux REAL DEFAULT NULL,
                    hxr_peak_time TEXT DEFAULT NULL,
                    hxr_sxr_peak_offset_seconds REAL DEFAULT NULL,
                    neupert_index REAL DEFAULT NULL
                );
            """)
            new_columns = [
                ("temperature_mk", "REAL DEFAULT NULL"),
                ("emission_measure", "REAL DEFAULT NULL"),
                ("hardness_ratio", "REAL DEFAULT NULL"),
                ("hxr_peak_flux", "REAL DEFAULT NULL"),
                ("hxr_peak_time", "TEXT DEFAULT NULL"),
                ("hxr_sxr_peak_offset_seconds", "REAL DEFAULT NULL"),
                ("neupert_index", "REAL DEFAULT NULL")
            ]
            for col_name, col_type in new_columns:
                try:
                    conn.execute(f"ALTER TABLE flare_catalog ADD COLUMN {col_name} {col_type};")
                except sqlite3.OperationalError:
                    pass
            conn.execute("CREATE INDEX IF NOT EXISTS idx_telemetry_time ON aligned_telemetry(timestamp);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_catalog_peak ON flare_catalog(peak_time);")
            conn.commit()

    def write_aligned_state(self, state: AlignedStateVector):
        query = """
            INSERT OR REPLACE INTO aligned_telemetry 
            (timestamp, solexs_flux, solexs_bg, solexs_saturated, hel1os_flux, hel1os_bg, hel1os_saturated, hardness_ratio, system_status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
        """
        start_time = time.time()
        try:
            with self.get_connection() as conn:
                conn.execute(query, (
                    state.timestamp.isoformat(),
                    state.solexs_flux,
                    state.solexs_bg,
                    1 if state.solexs_saturated else 0,
                    state.hel1os_flux,
                    state.hel1os_bg,
                    1 if state.hel1os_saturated else 0,
                    state.hardness_ratio,
                    state.system_status
                ))
                conn.commit()
            duration = time.time() - start_time
            MetricsRegistry().set_gauge("database_write_time_seconds", duration)
        except Exception as e:
            MetricsRegistry().increment_counter("database_errors_total")
            raise e

    def write_aligned_states_batch(self, df: pd.DataFrame):
        if df.empty:
            return
        records = []
        for _, row in df.iterrows():
            ts = row['timestamp']
            ts_str = ts.isoformat() if isinstance(ts, datetime) else str(ts)
            records.append((
                ts_str,
                float(row['solexs_flux_clean']),
                float(row['solexs_bg_flux']),
                1 if row.get('solexs_saturated', False) else 0,
                float(row['hel1os_flux_clean']),
                float(row['hel1os_bg_flux']),
                1 if row.get('hel1os_saturated', False) else 0,
                float(row.get('hardness_ratio', 0.0)),
                str(row.get('system_status', 'NOMINAL'))
            ))
        query = """
            INSERT OR REPLACE INTO aligned_telemetry 
            (timestamp, solexs_flux, solexs_bg, solexs_saturated, hel1os_flux, hel1os_bg, hel1os_saturated, hardness_ratio, system_status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
        """
        start_time = time.time()
        try:
            with self.get_connection() as conn:
                conn.executemany(query, records)
                conn.commit()
            duration = time.time() - start_time
            MetricsRegistry().set_gauge("database_write_time_seconds", duration)
        except Exception as e:
            MetricsRegistry().increment_counter("database_errors_total")
            raise e

    def get_historical_telemetry(self, start_time: datetime, end_time: datetime) -> pd.DataFrame:
        query = """
            SELECT * FROM aligned_telemetry 
            WHERE timestamp >= ? AND timestamp <= ?
            ORDER BY timestamp ASC;
        """
        with self.get_connection() as conn:
            df = pd.read_sql_query(query, conn, params=(start_time.isoformat(), end_time.isoformat()))
        if not df.empty:
            df['timestamp'] = pd.to_datetime(df['timestamp'], format='ISO8601', utc=True)
        return df

    def register_flare_event(self, start_time: datetime, peak_time: datetime, end_time: datetime, peak_flux: float, flare_class: str, confidence: float,
                             temperature_mk: Optional[float] = None, emission_measure: Optional[float] = None, hardness_ratio: Optional[float] = None,
                             hxr_peak_flux: Optional[float] = None, hxr_peak_time: Optional[str] = None, hxr_sxr_peak_offset_seconds: Optional[float] = None,
                             neupert_index: Optional[float] = None):
        query = """
            INSERT INTO flare_catalog (start_time, peak_time, end_time, peak_flux, flare_class, confidence,
                                      temperature_mk, emission_measure, hardness_ratio, hxr_peak_flux, hxr_peak_time,
                                      hxr_sxr_peak_offset_seconds, neupert_index)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """
        with self.get_connection() as conn:
            conn.execute(query, (
                start_time.isoformat(),
                peak_time.isoformat(),
                end_time.isoformat(),
                peak_flux,
                flare_class,
                confidence,
                temperature_mk,
                emission_measure,
                hardness_ratio,
                hxr_peak_flux,
                hxr_peak_time,
                hxr_sxr_peak_offset_seconds,
                neupert_index
            ))
            conn.commit()

    def get_flare_catalog(self, limit: int = 100) -> pd.DataFrame:
        query = f"""
            SELECT * FROM flare_catalog
            ORDER BY peak_time DESC
            LIMIT ?;
        """
        with self.get_connection() as conn:
            df = pd.read_sql_query(query, conn, params=(limit,))
        if not df.empty:
            df['start_time'] = pd.to_datetime(df['start_time'])
            df['peak_time'] = pd.to_datetime(df['peak_time'])
            df['end_time'] = pd.to_datetime(df['end_time'])
        return df

class LiveStateCache:
    """
    Simulates a Redis in-memory cache to manage sliding window histories for 
    real-time feature engineering. Restarts pull missing history from the DB.
    """
    def __init__(self, db: SolarFlareDatabase, max_history_seconds: Optional[int] = None):
        self.db = db
        config = AppConfig().storage
        self.max_history_seconds = max_history_seconds or config.get("max_history_seconds", 7200)
        self.buffer = collections.deque()

    def push(self, state: AlignedStateVector):
        self.buffer.append(state)
        latest_time = self.buffer[-1].timestamp
        while self.buffer and (latest_time - self.buffer[0].timestamp).total_seconds() > self.max_history_seconds:
            self.buffer.popleft()
            
    def get_sliding_window_df(self, window_seconds: int) -> pd.DataFrame:
        if not self.buffer:
            return self._hydrate_from_db(window_seconds)
        latest_time = self.buffer[-1].timestamp
        cutoff_time = latest_time - timedelta(seconds=window_seconds)
        if self.buffer[0].timestamp <= cutoff_time:
            valid_states = [s for s in self.buffer if s.timestamp >= cutoff_time]
            return self._states_to_df(valid_states)
        return self._hydrate_from_db_hybrid(cutoff_time, latest_time)

    def _states_to_df(self, states: List[AlignedStateVector]) -> pd.DataFrame:
        data = []
        for s in states:
            data.append({
                "timestamp": s.timestamp,
                "solexs_flux": s.solexs_flux,
                "solexs_bg": s.solexs_bg,
                "solexs_saturated": s.solexs_saturated,
                "hel1os_flux": s.hel1os_flux,
                "hel1os_bg": s.hel1os_bg,
                "hel1os_saturated": s.hel1os_saturated,
                "hardness_ratio": s.hardness_ratio,
                "system_status": s.system_status
            })
        return pd.DataFrame(data)

    def _hydrate_from_db(self, window_seconds: int) -> pd.DataFrame:
        end_time = datetime.now(timezone.utc)
        start_time = end_time - timedelta(seconds=window_seconds)
        df_db = self.db.get_historical_telemetry(start_time, end_time)
        if not df_db.empty:
            for _, row in df_db.iterrows():
                state = AlignedStateVector(
                    timestamp=row['timestamp'].to_pydatetime() if hasattr(row['timestamp'], 'to_pydatetime') else row['timestamp'],
                    solexs_flux=row['solexs_flux'],
                    solexs_bg=row['solexs_bg'],
                    solexs_saturated=bool(row['solexs_saturated']),
                    hel1os_flux=row['hel1os_flux'],
                    hel1os_bg=row['hel1os_bg'],
                    hel1os_saturated=bool(row['hel1os_saturated']),
                    hardness_ratio=row['hardness_ratio'],
                    system_status=row['system_status']
                )
                self.buffer.append(state)
        return df_db

    def _hydrate_from_db_hybrid(self, cutoff_time: datetime, latest_time: datetime) -> pd.DataFrame:
        df_db = self.db.get_historical_telemetry(cutoff_time, self.buffer[0].timestamp)
        db_records = []
        if not df_db.empty:
            for _, row in df_db.iterrows():
                db_records.append({
                    "timestamp": row['timestamp'],
                    "solexs_flux": row['solexs_flux'],
                    "solexs_bg": row['solexs_bg'],
                    "solexs_saturated": bool(row['solexs_saturated']),
                    "hel1os_flux": row['hel1os_flux'],
                    "hel1os_bg": row['hel1os_bg'],
                    "hel1os_saturated": bool(row['hel1os_saturated']),
                    "hardness_ratio": row['hardness_ratio'],
                    "system_status": row['system_status']
                })
        df_mem = self._states_to_df(list(self.buffer))
        if db_records:
            df_db_formatted = pd.DataFrame(db_records)
            combined = pd.concat([df_db_formatted, df_mem], ignore_index=True)
            combined.drop_duplicates(subset=["timestamp"], inplace=True)
            combined.sort_values(by="timestamp", inplace=True)
            return combined
        return df_mem
