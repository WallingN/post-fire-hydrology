import pyarrow as pa


# 1. Schema for Python ETL -> Rust Fire Simulation
WATERSHED_GRID_SCHEMA = pa.schema([
    pa.field("cell_id", pa.int64(), nullable=False),
    pa.field("watershed_id", pa.string(), nullable=False),
    pa.field("row", pa.int32(), nullable=False),
    pa.field("col", pa.int32(), nullable=False),
    pa.field("elevation_m", pa.float32(), nullable=False),
    pa.field("slope_deg", pa.float32(), nullable=False),
    pa.field("aspect_deg", pa.float32(), nullable=False),
    pa.field("fuel_load", pa.float32(), nullable=False),
    pa.field("base_cn", pa.float32(), nullable=False),
    pa.field("is_burnable", pa.bool_(), nullable=False),
])

# 2. Schema for Rust Fire Simulation -> Julia Hydrology
BURN_SEVERITY_SCHEMA = pa.schema([
    pa.field("mc_run_id", pa.int32(), nullable=False),
    pa.field("cell_id", pa.int64(), nullable=False),
    pa.field("watershed_id", pa.string(), nullable=False),
    pa.field("severity_class", pa.int8(), nullable=False),
    pa.field("burn_prob", pa.float32(), nullable=False),
])