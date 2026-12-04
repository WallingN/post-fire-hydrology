from pathlib import Path
import tomllib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from schemas import WATERSHED_GRID_SCHEMA


def main() -> None:
    # 1. Load shared root config.toml
    root_dir = Path(__file__).resolve().parent.parent
    with open(root_dir / "config.toml", "rb") as f:
        config = tomllib.load(f)

    rng = np.random.default_rng(config["project"]["random_seed"])
    out_path = root_dir / config["paths"]["watershed_grid_parquet"]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 2. Generate a synthetic 20x20 grid (400 cells)
    n_rows, n_cols = 20, 20
    rows, cols = np.meshgrid(np.arange(n_rows, dtype=np.int32), np.arange(n_cols, dtype=np.int32), indexing="ij")
    rows = rows.ravel()
    cols = cols.ravel()
    n_cells = len(rows)

    # Create a simple sloped terrain (higher in NE, draining toward SW)
    elevation_m = (100.0 + (n_rows - rows) * 12.0 + cols * 8.0 + rng.normal(0, 2.0, n_cells)).astype(np.float32)
    slope_deg = np.clip(rng.normal(18.0, 6.0, n_cells), 0.0, 60.0).astype(np.float32)
    aspect_deg = rng.uniform(0.0, 360.0, n_cells).astype(np.float32)
    fuel_load = rng.uniform(0.2, 0.95, n_cells).astype(np.float32)
    base_cn = rng.uniform(55.0, 82.0, n_cells).astype(np.float32)

    # Make the outer border non-burnable (e.g., water/urban boundary)
    is_burnable = (rows > 0) & (rows < n_rows - 1) & (cols > 0) & (cols < n_cols - 1)

    df = pd.DataFrame({
        "cell_id": np.arange(n_cells, dtype=np.int64),
        "watershed_id": ["SLO_Creek"] * n_cells,
        "row": rows,
        "col": cols,
        "elevation_m": elevation_m,
        "slope_deg": slope_deg,
        "aspect_deg": aspect_deg,
        "fuel_load": fuel_load,
        "base_cn": base_cn,
        "is_burnable": is_burnable,
    })

    # 3. Enforce strict PyArrow schema and write Parquet
    table = pa.Table.from_pandas(df, schema=WATERSHED_GRID_SCHEMA, preserve_index=False)
    pq.write_table(table, out_path)

    print(f"Wrote {table.num_rows} rows to {out_path}")


if __name__ == "__main__":
    main()
