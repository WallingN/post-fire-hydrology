import argparse
from pathlib import Path
import tomllib
import duckdb
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root_dir = Path(__file__).resolve().parent.parent
    with open(root_dir / "config.toml", "rb") as f:
        config = tomllib.load(f)

    parser = argparse.ArgumentParser(description="Visualize spatial fire simulation results.")
    parser.add_argument(
        "--run",
        type=int,
        default=None,
        help="Specific mc_run_id to plot (defaults to the run with the largest burn area).",
    )
    args = parser.parse_args()

    grid_path = root_dir / config["paths"]["watershed_grid_parquet"]
    burn_path = root_dir / config["paths"]["burn_severity_parquet"]

    # Pick either the requested run or the run with the most burned cells
    if args.run is None:
        top_run = duckdb.sql(f"""
            SELECT mc_run_id, SUM(CASE WHEN severity_class > 0 THEN 1 ELSE 0 END) AS burned_cells
            FROM '{burn_path}'
            GROUP BY mc_run_id
            ORDER BY burned_cells DESC
            LIMIT 1
        """).fetchall()[0]
        run_id, burned_count = top_run[0], top_run[1]
        print(f"Auto-selected Run #{run_id} ({burned_count:,} burned cells)")


    # Join terrain and burn outputs for the selected run
    df = duckdb.sql(f"""
        SELECT 
            g.row,
            g.col,
            g.watershed_id,
            g.elevation_m,
            b.burn_prob,
            b.severity_class
        FROM '{grid_path}' g
        JOIN '{burn_path}' b ON g.cell_id = b.cell_id
        WHERE b.mc_run_id = {run_id}
    """).df()

    watershed_name = df["watershed_id"].iloc[0]
    n_rows = int(df["row"].max()) + 1
    n_cols = int(df["col"].max()) + 1

    # Allocate NaN grids so pixels outside the watershed boundary stay transparent/blank
    elev_grid = np.full((n_rows, n_cols), np.nan, dtype=np.float32)
    run_grid = np.full((n_rows, n_cols), np.nan, dtype=np.float32)
    prob_grid = np.full((n_rows, n_cols), np.nan, dtype=np.float32)

    rows = df["row"].to_numpy()
    cols = df["col"].to_numpy()

    elev_grid[rows, cols] = df["elevation_m"].to_numpy()
    run_grid[rows, cols] = df["severity_class"].to_numpy()
    prob_grid[rows, cols] = df["burn_prob"].to_numpy()

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Panel 1: Real Watershed Topography
    im0 = axes[0].imshow(elev_grid, cmap="terrain")
    axes[0].set_title(f"{watershed_name} Elevation (m)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046)

    # Panel 2: Single Fire Scar
    im1 = axes[1].imshow(run_grid, cmap="YlOrRd", vmin=0, vmax=3)
    axes[1].set_title(f"Run #{run_id} Burn Severity (0–3)")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, ticks=[0, 1, 2, 3])

    # Panel 3: Monte Carlo Burn Probability
    im2 = axes[2].imshow(prob_grid, cmap="inferno", vmin=0)
    axes[2].set_title(f"Burn Probability ({config['fire_model']['num_monte_carlo_runs']} Runs)")
    fig.colorbar(im2, ax=axes[2], fraction=0.046)

    for ax in axes:
        ax.set_xlabel("Grid Col (30m pixels)")
        ax.set_ylabel("Grid Row (30m pixels)")

    plt.tight_layout()
    out_img = root_dir / "data" / f"{watershed_name.lower()}_fire_diagnostic.png"
    plt.savefig(out_img, dpi=150)
    print(f"Saved plot to {out_img}")
    plt.show()


if __name__ == "__main__":
    main()
