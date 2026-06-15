# Feast Feature Store Definitions for Solar Flare Platform
# These configurations register telemetry streaming feature views in the pipeline.

try:
    from feast import Entity, FeatureView, Field, ValueType
    from feast.types import Float32, Int64, String
    from feast.infra.offline_stores.contrib.postgres_offline_store.postgres_source import PostgreSQLSource
    FEAST_AVAILABLE = True
except ImportError:
    FEAST_AVAILABLE = False

if FEAST_AVAILABLE:
    # 1. Entity Definition: The satellite/observatory source
    aditya_satellite = Entity(
        name="satellite_id",
        value_type=ValueType.STRING,
        description="Unique identifier for solar observation satellites"
    )

    # 2. Ingestion Sources
    telemetry_source = PostgreSQLSource(
        name="aligned_telemetry_source",
        query="SELECT * FROM aligned_telemetry",
        timestamp_field="timestamp",
        created_timestamp_column="timestamp"
    )

    # 3. Dynamic Feature View Definition
    telemetry_features_view = FeatureView(
        name="solar_telemetry_features",
        entities=[aditya_satellite],
        ttl=None, # Infinite TTL for solar archives
        schema=[
            Field(name="solexs_flux", dtype=Float32),
            Field(name="solexs_bg", dtype=Float32),
            Field(name="hel1os_flux", dtype=Float32),
            Field(name="hel1os_bg", dtype=Float32),
            Field(name="hardness_ratio", dtype=Float32),
            Field(name="system_status", dtype=String),
        ],
        online=True, # Expose to online Redis store for sub-millisecond lookup
        source=telemetry_source
    )
else:
    # Fallback configuration parameters for non-Feast environments
    class MockFeastDefinition:
        def __init__(self):
            self.entity_name = "satellite_id"
            self.features = ["solexs_flux", "solexs_bg", "hel1os_flux", "hel1os_bg", "hardness_ratio"]
            self.online_store = "Redis"
            self.offline_store = "PostgreSQL / S3"
            
    print("[INFO] Feast library not available. Loaded default telemetry feature metadata schema.")
