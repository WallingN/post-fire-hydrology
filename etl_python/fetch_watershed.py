import argparse
from pathlib import Path
import tomllib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import py3dep
from pygeohydro import WBD, nlcd_bygeom

from schemas import WATERSHED_GRID_SCHEMA


def load_config(config_path: Path | None = None) -> dict:
    """Loads the shared root config.toml."""
    if config_path is None:
        config_path = Path(__file__).resolve().parent.parent / "config.toml"
    with open(config_path, "rb") as f:
        return tomllib.load(f)


def fetch_watershed_grid(
    watershed_id: str,
    config: dict | None = None,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """
    Downloads 30m DEM, slope, aspect, and NLCD land cover for a configured watershed,
    maps physical parameters from config.toml, and writes a validated Parquet file.
    """
    root_dir = Path(__file__).resolve().parent.parent
    if config is None:
        config = load_config(root_dir / "config.toml")

    spatial_cfg = config["spatial"]
    huc_map = spatial_cfg["watershed_hucs"]
    nlcd_cfg = spatial_cfg["nlcd_mapping"]

    if watershed_id not in huc_map:
        available = ", ".join(huc_map.keys())
        raise ValueError(f"Unknown watershed '{watershed_id}'. Configured options: {available}")

    huc_id = huc_map[watershed_id]
    crs = spatial_cfg["crs"]
    res = float(spatial_cfg["resolution_m"])
    nlcd_year = int(spatial_cfg["nlcd_year"])

    if output_path is None:
        output_path = root_dir / config["paths"]["watershed_grid_parquet"]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Fetch watershed boundary polygon
    print(f"[{watershed_id}] Fetching USGS WBD boundary (HUC-12: {huc_id})...")
    wbd = WBD("huc12")
    basin = wbd.byids("huc12", [huc_id]).to_crs(crs)
    geom = basin.geometry.iloc[0]

    # 2. Fetch 3DEP terrain layers
    print(f"[{watershed_id}] Downloading {res}m DEM, Slope, and Aspect...")
    dem = py3dep.get_map("DEM", geom, resolution=res, geo_crs=crs, crs=crs)
    slope = py3dep.get_map("Slope Degrees", geom, resolution=res, geo_crs=crs, crs=crs)
    aspect = py3dep.get_map("Aspect Degrees", geom, resolution=res, geo_crs=crs, crs=crs)

    # 3. Fetch NLCD land cover in native CONUS Albers (EPSG:5070), then snap to DEM (EPSG:3310)
    print(f"[{watershed_id}] Downloading NLCD {nlcd_year} Land Cover...")
    nlcd = nlcd_bygeom(
        basin.to_crs("EPSG:5070"),
        resolution=res,
        years={"cover": [nlcd_year]},
        crs="EPSG:5070",
    )
    cover = nlcd[basin.index[0]][f"cover_{nlcd_year}"].rio.reproject_match(dem)


    elev_arr = dem.values.squeeze()
    slope_arr = slope.values.squeeze()
    aspect_arr = aspect.values.squeeze()
    cover_arr = cover.values.squeeze()

    # Mask valid pixels inside watershed polygon
    valid_mask = ~np.isnan(elev_arr) & (cover_arr > 0)
    rows, cols = np.where(valid_mask)

    elev_v = elev_arr[valid_mask].astype(np.float32)
    slope_v = np.nan_to_num(slope_arr[valid_mask], nan=0.0).astype(np.float32)
    aspect_v = np.nan_to_num(aspect_arr[valid_mask], nan=0.0).astype(np.float32)
    cov_v = cover_arr[valid_mask].astype(np.int32)

    # 4. Map NLCD classes using config parameters
    is_burnable = ~np.isin(cov_v, nlcd_cfg["non_burnable_codes"])

    fuel_load = np.full(len(cov_v), nlcd_cfg["default_fuel_load"], dtype=np.float32)
    fuel_load[cov_v == 52] = nlcd_cfg["shrub_fuel_load"]
    fuel_load[np.isin(cov_v, [41, 42, 43])] = nlcd_cfg["forest_fuel_load"]
    fuel_load[np.isin(cov_v, [71, 81])] = nlcd_cfg["grass_fuel_load"]
    fuel_load[~is_burnable] = 0.0

    base_cn = np.full(len(cov_v), nlcd_cfg["default_cn"], dtype=np.float32)
    base_cn[np.isin(cov_v, [21, 22, 23, 24])] = nlcd_cfg["urban_cn"]
    base_cn[np.isin(cov_v, [41, 42, 43])] = nlcd_cfg["forest_cn"]
    base_cn[cov_v == 52] = nlcd_cfg["shrub_cn"]
    base_cn[cov_v == 71] = nlcd_cfg["grass_cn"]
    base_cn[cov_v == 11] = nlcd_cfg["water_cn"]

    # 5. Build DataFrame and enforce PyArrow schema
    df = pd.DataFrame({
        "cell_id": np.arange(len(rows), dtype=np.int64),
        "watershed_id": [watershed_id] * len(rows),
        "row": rows.astype(np.int32),
        "col": cols.astype(np.int32),
        "elevation_m": elev_v,
        "slope_deg": slope_v,
        "aspect_deg": aspect_v,
        "fuel_load": fuel_load,
        "base_cn": base_cn,
        "is_burnable": is_burnable,
    })

    table = pa.Table.from_pandas(df, schema=WATERSHED_GRID_SCHEMA, preserve_index=False)
    pq.write_table(table, output_path)
    print(f"[{watershed_id}] Wrote {table.num_rows:,} cells to {output_path}")

    return df


if __name__ == "__main__":
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Fetch real watershed spatial grid to Parquet.")
    parser.add_argument(
        "--watershed",
        type=str,
        default=cfg["spatial"]["active_watershed"],
        help="Watershed key from config.toml [spatial.watershed_hucs]",
    )
    args = parser.parse_args()
    fetch_watershed_grid(watershed_id=args.watershed, config=cfg)
